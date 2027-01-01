// Exact payload rows of an IVF index's stored documents (#23), recovered from its fast list storage
// (tieredq_fast_rows.h), so rescoring stages need no row-major copy of the codes.
#include "tieredq/tieredq.h"
#include "tieredq_fast_fine.h"
#include "tieredq_fast_rows.h"

namespace tq {
using tieredq_detail::bad;
namespace { constexpr uint32_t padding_id=UINT32_MAX; }

std::vector<uint32_t> TieredQIVFIndex::id_documents() const {
  std::vector<uint32_t> documents(size_,padding_id);
  for (uint32_t list=0;list<lists();++list)
    ids_.for_each(list,[&](size_t position,uint32_t id) { documents[id]=uint32_t(list_begin_[list]+position); });
  for (uint32_t list=0;list<lists();++list) added_.visit(list,[&](size_t first,size_t count) {
    for (size_t document=first;document<first+count;++document) documents[added_.row_at(0,document)]=uint32_t(document);
  });
  return documents;
}

void TieredQIVFIndex::document_rows(const uint32_t* documents,size_t count,uint8_t* rows) const {
  if (!count) return;
  if (!documents || !rows) bad("null document buffer");
  const TieredQ& model=codec();
  for (size_t i=0;i<count;++i)
    if (added_.holds(0,documents[i]) ? documents[i]>=documents_.size() || added_.row_at(0,documents[i])==padding_id
                                     : !live(documents[i])) bad("invalid stored document");
  std::vector<uint8_t> cids;
  if (documents_.fast_->centroid.empty()) {
    cids.resize(count);
    for (size_t i=0;i<count;++i) cids[i]=uint8_t(place_of(documents[i]).list);
  }
  if (documents_.fine_tiers_) {
    const auto& fine=*documents_.fine_tiers_;
    const size_t pstride=fine.prefix.bytes_per_vector();
    std::vector<uint8_t> prefix_rows(tieredq_detail::product(count,pstride));
    fine.reader->read(*documents_.fast_,documents,count,prefix_rows.data(),cids.empty() ? nullptr : cids.data());
    const size_t fine_stride=fine.fine_row_bytes();
    std::vector<uint8_t> fine_rows(tieredq_detail::product(count,fine_stride));
    for (size_t i=0;i<count;++i)
      std::memcpy(fine_rows.data()+i*fine_stride,documents_.fine_.data()+size_t(documents[i])*fine_stride,fine_stride);
    fine.join(model,prefix_rows.data(),fine_rows.data(),count,rows);
    return;
  }
  tieredq_detail::read_fast_rows(*documents_.fast_,model.coded_dimensions(),model.code_bytes(),
                                 model.bytes_per_vector(),documents,count,rows,cids.empty() ? nullptr : cids.data());
}
} // namespace tq
