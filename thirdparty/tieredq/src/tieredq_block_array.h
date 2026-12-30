// Fast-storage array that owns its elements or borrows a caller's read-only buffer (TieredQListBlocks scans blocks in
// caller memory without copying). Reads go through one resolved pointer, so they cost what a std::vector's do;
// mutation is valid only while the array owns its data.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tq::tieredq_detail {
template<class T>
class BlockArray {
 public:
  using value_type = T;
  BlockArray() = default;
  BlockArray(std::vector<T> owned) : owned_(std::move(owned)) { refresh(); }
  BlockArray(const BlockArray& other) : owned_(other.owned_),borrowed_(other.borrowed_) { adopt_view(other); }
  BlockArray(BlockArray&& other) noexcept : owned_(std::move(other.owned_)),borrowed_(other.borrowed_) {
    adopt_view(other);
    other.release();
  }
  BlockArray& operator=(BlockArray other) noexcept {
    owned_=std::move(other.owned_); borrowed_=other.borrowed_;
    adopt_view(other);
    return *this;
  }
  const T* data() const { return data_; }
  T* data() { require_owned(); return owned_.data(); }
  size_t size() const { return size_; }
  bool empty() const { return !size_; }
  size_t max_size() const { return owned_.max_size(); }
  const T& operator[](size_t i) const { return data_[i]; }
  T& operator[](size_t i) { return data()[i]; }
  const T* begin() const { return data_; }
  const T* end() const { return data_+size_; }
  T* begin() { return data(); }
  T* end() { return data()+size_; }
  // Capacity of owned storage only: borrowed bytes belong to the caller.
  size_t capacity() const { return owned_.capacity(); }
  void reserve(size_t n) { require_owned(); owned_.reserve(n); refresh(); }
  void resize(size_t n,T value=T()) { require_owned(); owned_.resize(n,value); refresh(); }
  void assign(size_t n,T value) { require_owned(); owned_.assign(n,value); refresh(); }
  // Points readers at count caller-owned elements, which must outlive every read; drops owned storage.
  void borrow(const T* data,size_t count) {
    if (!borrowed_) std::vector<T>().swap(owned_);
    borrowed_=true; data_=data; size_=count;
  }
  const std::vector<T>& owned() const { return owned_; }

 private:
  void require_owned() const { if (borrowed_) throw std::logic_error("TieredQ: borrowed fast storage is read-only"); }
  void refresh() { data_=owned_.data(); size_=owned_.size(); }
  void adopt_view(const BlockArray& other) {
    if (borrowed_) { data_=other.data_; size_=other.size_; }
    else refresh();
  }
  void release() { owned_.clear(); borrowed_=false; refresh(); }
  std::vector<T> owned_;
  const T* data_ = nullptr;
  size_t size_ = 0;
  bool borrowed_ = false;
};
} // namespace tq::tieredq_detail
