#include "tieredq_parallel.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_io.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#ifdef TQ_URING
#include <liburing.h>
#endif
#include <limits>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr uint32_t row_file_magic=0x57525154;  // "TQRW"
// SQ8 rows decoded per worker block.
constexpr size_t sq8_parallel_rows=1024;
constexpr size_t row_file_header_bytes=2*sizeof(uint32_t)+3*sizeof(uint64_t);

void check_row_id(uint32_t id,size_t rows) { if (id>=rows) bad("row id out of range"); }

std::string system_error(const char* what,const std::string& path) {
  return std::string(what)+" "+path+": "+std::strerror(errno);
}
void read_exact(int fd,uint8_t* out,size_t bytes,off_t offset) {
  while (bytes) {
    const ssize_t got=::pread(fd,out,bytes,offset);
    if (got<0 && errno==EINTR) continue;
    if (got<=0) bad(got<0 ? std::string("row read failed: ")+std::strerror(errno) : "truncated row file");
    out+=got; bytes-=size_t(got); offset+=got;
  }
}
void write_exact(int fd,const uint8_t* data,size_t bytes,off_t offset) {
  while (bytes) {
    const ssize_t put=::pwrite(fd,data,bytes,offset);
    if (put<0 && errno==EINTR) continue;
    if (put<=0) bad(std::string("row write failed: ")+std::strerror(errno));
    data+=put; bytes-=size_t(put); offset+=put;
  }
}
// One planned positioned read: `bytes` from `offset` into `into`, of which the first `needed` must arrive (direct
// reads may stop short at the end of the file).
struct RowRead { size_t offset, bytes, needed; uint8_t* into; };
constexpr size_t max_queue_depth=4096;

// Completes a planned read from `got` bytes on, one pread at a time.
void read_planned(int fd,const RowRead& row,size_t got) {
  while (got<row.needed) {
    const ssize_t n=::pread(fd,row.into+got,row.bytes-got,off_t(row.offset+got));
    if (n<0 && errno==EINTR) continue;
    if (n<=0) bad(n<0 ? std::string("row read failed: ")+std::strerror(errno) : "truncated row file");
    got+=size_t(n);
  }
}

#ifdef TQ_URING
// One ring per thread: read() runs concurrently on search workers, and a ring is not thread-safe.
struct ThreadRing {
  io_uring ring{};
  unsigned entries=0;
  ~ThreadRing() { reset(); }
  void reset() {
    if (entries) { io_uring_queue_exit(&ring); entries=0; }
  }
  io_uring& at_least(unsigned depth) {
    if (entries>=depth) return ring;
    reset();
    if (const int error=io_uring_queue_init(depth,&ring,0)) bad(std::string("io_uring setup failed: ")+std::strerror(-error));
    entries=depth;
    return ring;
  }
};
// Keeps up to depth reads in flight, refilling as each completes; short reads finish with pread.
// On any error (submit, wait, CQE failure, or read_planned failure), cancels and drains every in-flight
// read before returning so no kernel write can race with caller/reused buffers and no stale CQE remains.
void read_concurrent(int fd,const std::vector<RowRead>& plan,size_t depth) {
  constexpr uint64_t cancel_tag=std::numeric_limits<uint64_t>::max();
  thread_local ThreadRing thread_ring;
  const unsigned window=unsigned(std::min(depth,plan.size()));
  io_uring& ring=thread_ring.at_least(window);
  std::vector<uint8_t> active(plan.size(),0);
  size_t queued=0,done=0,inflight=0,pending_sq=0;

  auto cancel_and_drain=[&]() noexcept {
    if (inflight) {
      size_t cancel_pending=0;
      for (size_t i=0;i<queued;++i) {
        if (!active[i]) continue;
        io_uring_sqe* sqe=io_uring_get_sqe(&ring);
        if (!sqe) break;
        io_uring_prep_cancel64(sqe,uint64_t(i),0);
        io_uring_sqe_set_data64(sqe,cancel_tag);
        ++cancel_pending;
      }
      if (cancel_pending) {
        int submitted=io_uring_submit(&ring);
        while (submitted==-EINTR) submitted=io_uring_submit(&ring);
        if (submitted>0) {
          inflight+=size_t(submitted);
          if (size_t(submitted)<cancel_pending) pending_sq+=cancel_pending-size_t(submitted);
        } else {
          pending_sq+=cancel_pending;
        }
      }
      while (inflight) {
        io_uring_cqe* cqe=nullptr;
        int err=io_uring_wait_cqe(&ring,&cqe);
        while (err==-EINTR) err=io_uring_wait_cqe(&ring,&cqe);
        if (err) { thread_ring.reset(); return; }
        io_uring_cqe_seen(&ring,cqe);
        --inflight;
      }
    }
    // If any prepared SQEs were never submitted, discard the ring so the next read() starts clean.
    if (pending_sq) thread_ring.reset();
  };

  try {
    while (done<plan.size()) {
      while (queued<plan.size() && inflight+pending_sq<window) {
        io_uring_sqe* sqe=io_uring_get_sqe(&ring);
        if (!sqe) break;
        const auto& row=plan[queued];
        io_uring_prep_read(sqe,fd,row.into,unsigned(row.bytes),row.offset);
        io_uring_sqe_set_data64(sqe,queued);
        active[queued]=1;
        ++queued;
        ++pending_sq;
      }
      while (pending_sq) {
        const int submitted=io_uring_submit(&ring);
        if (submitted==-EINTR) continue;
        if (submitted<0) bad(std::string("io_uring submit failed: ")+std::strerror(-submitted));
        if (submitted==0) {
          if (inflight) break;
          bad("io_uring submit made no progress");
        }
        const size_t n=std::min(pending_sq,size_t(submitted));
        inflight+=n;
        pending_sq-=n;
      }
      io_uring_cqe* cqe=nullptr;
      int error=io_uring_wait_cqe(&ring,&cqe);
      while (error==-EINTR) error=io_uring_wait_cqe(&ring,&cqe);
      if (error) bad(std::string("io_uring wait failed: ")+std::strerror(-error));
      const uint64_t tag=io_uring_cqe_get_data64(cqe);
      const int result=cqe->res;
      io_uring_cqe_seen(&ring,cqe);
      --inflight;
      if (tag>=plan.size()) bad("io_uring returned unexpected completion tag");
      active[size_t(tag)]=0;
      const auto& row=plan[size_t(tag)];
      if (result<0 && result!=-EINTR && result!=-EAGAIN) bad(std::string("row read failed: ")+std::strerror(-result));
      read_planned(fd,row,result>0 ? size_t(result) : 0);
      ++done;
    }
  } catch (...) {
    cancel_and_drain();
    throw;
  }
}
#endif
} // namespace

TieredQMemoryRows::TieredQMemoryRows(std::vector<uint8_t> data,size_t row_bytes)
    : data_(std::move(data)),row_bytes_(row_bytes),rows_(row_bytes ? data_.size()/row_bytes : 0) {
  if (!row_bytes_ || data_.size()%row_bytes_) bad("row data is not a whole number of rows");
}
void TieredQMemoryRows::read(const uint32_t* ids,size_t count,uint8_t* out) const {
  for (size_t i=0;i<count;++i) {
    check_row_id(ids[i],rows_);
    std::memcpy(out+i*row_bytes_,data_.data()+size_t(ids[i])*row_bytes_,row_bytes_);
  }
}

// Direct I/O: O_DIRECT where the platform has it, F_NOCACHE on macOS.
static int open_rows(const std::string& path,TieredQFileReads reads) {
  int flags=O_RDONLY|O_CLOEXEC;
#ifdef O_DIRECT
  if (reads==TieredQFileReads::direct) flags|=O_DIRECT;
#endif
  const int fd=::open(path.c_str(),flags);
  if (fd<0) bad(system_error(reads==TieredQFileReads::direct ? "cannot open row file for direct reads" : "cannot open row file",path));
#if !defined(O_DIRECT) && defined(F_NOCACHE)
  if (reads==TieredQFileReads::direct && ::fcntl(fd,F_NOCACHE,1)) { ::close(fd); bad(system_error("cannot disable caching of",path)); }
#elif !defined(O_DIRECT)
  if (reads==TieredQFileReads::direct) { ::close(fd); bad("direct reads are not supported on this platform"); }
#endif
  return fd;
}

TieredQFileRows::TieredQFileRows(const std::string& path,TieredQFileReads reads,size_t queue_depth)
    : reads_(reads),queue_depth_(queue_depth),path_(path) {
  if (!queue_depth_ || queue_depth_>max_queue_depth) bad("queue depth must be 1 to "+std::to_string(max_queue_depth));
  if (reads_!=TieredQFileReads::cached && reads_!=TieredQFileReads::direct) bad("invalid file reads");
  // The header is read through the cache; direct reads then use their own descriptor.
  fd_=open_rows(path,TieredQFileReads::cached);
  try {
    std::vector<uint8_t> bytes(row_file_header_bytes);
    read_exact(fd_,bytes.data(),bytes.size(),0);
    tieredq_detail::Reader header{bytes};
    if (header.u32()!=row_file_magic) bad("not a TieredQ row file: "+path);
    if (header.u32()!=format) bad("unsupported row file format");
    row_bytes_=size_t(header.u64()); rows_=size_t(header.u64()); fingerprint_=header.u64();  // 0 in older files
    struct stat info{};
    if (::fstat(fd_,&info)) bad(system_error("cannot stat row file",path));
    if (!row_bytes_ || rows_>(size_t(std::numeric_limits<off_t>::max())-2*data_alignment)/row_bytes_ ||
        size_t(info.st_size)!=data_alignment+rows_*row_bytes_)
      bad("row file size does not match its header");
    file_bytes_=size_t(info.st_size);
    if (reads_==TieredQFileReads::direct) { ::close(fd_); fd_=-1; fd_=open_rows(path,reads_); }
#ifdef POSIX_FADV_RANDOM
    // Candidates are scattered ids: readahead would only evict useful pages.
    else ::posix_fadvise(fd_,0,0,POSIX_FADV_RANDOM);
#endif
  } catch (...) { if (fd_>=0) ::close(fd_); throw; }
}
TieredQFileRows::~TieredQFileRows() { if (fd_>=0) ::close(fd_); }
bool TieredQFileRows::concurrent_reads_available() {
#ifdef TQ_URING
  return true;
#else
  return false;
#endif
}

// Cached rows read straight into out. Direct reads need block-aligned offsets, lengths and buffers: each candidate
// reads the pages covering its row (the last may end past the file) into its own slot, then copies the row out.
void TieredQFileRows::read(const uint32_t* ids,size_t count,uint8_t* out) const {
  if (!count) return;
  const bool direct=reads_==TieredQFileReads::direct;
  const size_t span=direct ? (row_bytes_+2*data_alignment-2)/data_alignment*data_alignment : 0;
  const size_t file_end=(file_bytes_+data_alignment-1)/data_alignment*data_alignment;
  struct Aligned { void operator()(uint8_t* p) const { std::free(p); } };
  thread_local std::unique_ptr<uint8_t,Aligned> pages;
  thread_local size_t page_bytes=0;
  if (direct && page_bytes<count*span) {
    pages.reset(static_cast<uint8_t*>(std::aligned_alloc(data_alignment,count*span)));
    if (!pages) { page_bytes=0; bad("cannot allocate direct read buffer"); }
    page_bytes=count*span;
  }
  thread_local std::vector<RowRead> plan;
  plan.resize(count);
  for (size_t i=0;i<count;++i) {
    check_row_id(ids[i],rows_);
    const size_t offset=data_alignment+size_t(ids[i])*row_bytes_;
    if (!direct) { plan[i]={offset,row_bytes_,row_bytes_,out+i*row_bytes_}; continue; }
    const size_t first=offset/data_alignment*data_alignment;
    const size_t last=std::min((offset+row_bytes_+data_alignment-1)/data_alignment*data_alignment,file_end);
    plan[i]={first,last-first,offset+row_bytes_-first,pages.get()+i*span};
  }
#ifdef TQ_URING
  if (queue_depth_>1) read_concurrent(fd_,plan,queue_depth_); else
#endif
  for (const auto& row:plan) read_planned(fd_,row,0);
  if (direct) for (size_t i=0;i<count;++i)
    std::memcpy(out+i*row_bytes_,plan[i].into+(data_alignment+size_t(ids[i])*row_bytes_-plan[i].offset),row_bytes_);
}

TieredQRowFileWriter::TieredQRowFileWriter(const std::string& path,size_t row_bytes)
    : path_(path),partial_(path+".partial"),row_bytes_(row_bytes) {
  if (!row_bytes_) bad("row file needs a positive row size");
  fd_=::open(partial_.c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0644);
  if (fd_<0) bad(system_error("cannot create row file",path));
}
TieredQRowFileWriter::~TieredQRowFileWriter() {
  if (fd_>=0) ::close(fd_);
  if (partial_.empty()) return;
  std::error_code ignored;
  std::filesystem::remove(partial_,ignored);
}
void TieredQRowFileWriter::append(const uint8_t* rows,size_t count) {
  write_at(rows_.load(),rows,count);
}
void TieredQRowFileWriter::write_at(size_t row_offset,const uint8_t* rows,size_t count) {
  if (fd_<0) bad("row file is finished");
  if (count && !rows) bad("null row data");
  if (!count) return;
  constexpr size_t start=TieredQFileRows::data_alignment;
  const size_t max_rows=(std::numeric_limits<off_t>::max()-start)/row_bytes_;
  if (row_offset>max_rows || count>max_rows-row_offset) bad("row file too large");
  write_exact(fd_,rows,count*row_bytes_,off_t(start+row_offset*row_bytes_));
  const size_t end=row_offset+count;
  size_t current=rows_.load();
  while (current<end && !rows_.compare_exchange_weak(current,end)) {}
}
// The header goes last, so an unfinished file is never mistaken for a complete one.
void TieredQRowFileWriter::finish(uint64_t fingerprint) {
  if (fd_<0) bad("row file is finished");
  tieredq_detail::Writer header;
  header.u32(row_file_magic); header.u32(TieredQFileRows::format); header.u64(row_bytes_); header.u64(rows_.load());
  header.u64(fingerprint);
  header.data.resize(TieredQFileRows::data_alignment,0);
  write_exact(fd_,header.data.data(),header.data.size(),0);
  const int closed=::close(fd_);
  fd_=-1;
  if (closed) bad(std::string("row file close failed: ")+std::strerror(errno));
  tieredq_detail::replace_file(partial_,path_);
  partial_.clear();
}

TieredQSQ8Rows::TieredQSQ8Rows(std::shared_ptr<const TieredQRowSource> codes,std::vector<float> scales,
                               std::vector<float> offsets)
    : codes_(std::move(codes)),scales_(std::move(scales)),offsets_(std::move(offsets)) {
  if (!codes_) bad("null SQ8 code source");
  if (scales_.empty() || offsets_.size()!=scales_.size()) bad("SQ8 needs one scale and one offset per dimension");
  if (codes_->row_bytes()!=scales_.size()) bad("SQ8 rows must hold one int8 code per dimension");
  for (size_t j=0;j<scales_.size();++j)
    if (!std::isfinite(scales_[j]) || !std::isfinite(offsets_[j])) bad("SQ8 scales and offsets must be finite");
}

void TieredQSQ8Rows::decode(const uint32_t* ids,size_t count,float* out) const {
  const size_t d=dimensions();
  thread_local std::vector<uint8_t> codes;
  codes.resize(count*d);
  codes_->read(ids,count,codes.data());
  for (size_t i=0;i<count;++i)
    for (size_t j=0;j<d;++j) out[i*d+j]=float(int8_t(codes[i*d+j]))*scales_[j]+offsets_[j];
}

TieredQIVFIndex::RowLoader sq8_row_loader(const int8_t* codes,size_t rows,std::vector<float> scales,
                                          std::vector<float> offsets) {
  if (!codes && rows) bad("null SQ8 codes");
  if (scales.empty() || offsets.size()!=scales.size()) bad("SQ8 needs one scale and one offset per dimension");
  for (size_t j=0;j<scales.size();++j)
    if (!std::isfinite(scales[j]) || !std::isfinite(offsets[j])) bad("SQ8 scales and offsets must be finite");
  return [codes,rows,scales=std::move(scales),offsets=std::move(offsets)](const uint32_t* ids,size_t count,float* out) {
    const size_t d=scales.size();
    for (size_t i=0;i<count;++i) if (ids[i]>=rows) bad("SQ8 row id out of range");
    tieredq_detail::parallel_for(count, [&](size_t i) {
      const int8_t* code=codes+size_t(ids[i])*d;
      float* row=out+i*d;
      for (size_t j=0;j<d;++j) row[j]=float(code[j])*scales[j]+offsets[j];
    }, count>=sq8_parallel_rows ? 0 : 1);
  };
}
} // namespace tq
