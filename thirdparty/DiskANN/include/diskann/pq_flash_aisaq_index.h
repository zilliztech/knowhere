// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef PQ_FLASH_AISAQ_INDEX_H
#define PQ_FLASH_AISAQ_INDEX_H

#include "diskann/aisaq_neighbor_priority_queue.h"
#include "diskann/pq_flash_index.h"
#include "diskann/timer.h"

#pragma once
namespace diskann {
class AisaqPQDataGetter final : public PQDataGetter {
 public:
    AisaqPQDataGetter(class AisaqPQReader &reader, class AisaqPQReaderContext &context,
                      uint32_t max_ios, const uint32_t *original_ids)
        : reader_(reader), context_(context), max_ios_(max_ios), original_ids_(original_ids) {}
    _u64 get_origin_id(_u64 id) override { return original_ids_ ? original_ids_[id] : id; }
    void gather(unsigned *ids, _u64 count, _u64 chunks, _u8 *out) override;

 private:
    AisaqPQReader &reader_;
    AisaqPQReaderContext &context_;
    uint32_t max_ios_;
    const uint32_t *original_ids_;
};

template<typename T>
class PQFlashAisaqIndex: public PQFlashIndex<T> {
public:
    PQFlashAisaqIndex<T>(std::shared_ptr<AlignedFileReader> fileReader,
                diskann::Metric metric = diskann::Metric::L2);
    // sector # on disk where node_id is present with in the graph part
    virtual ~PQFlashAisaqIndex<T>();
    uint64_t get_node_sector(uint64_t node_id);

    // ptr to start of the node
    char *offset_to_node(char *sector_buf, uint64_t node_id);

    // returns region of `node_buf` containing [NNBRS][NBR_ID(uint32_t)]
    uint32_t *offset_to_node_nhood(char *node_buf);

    // returns region of `node_buf` containing [COORD(T)]
    T *offset_to_node_coords(char *node_buf);

    char *aisaq_offset_to_node_aisaq_data(char *node_buf);
    uint64_t aisaq_cal_size();
    int aisaq_init(const diskann::aisaq_pq_io_engine pq_io_engine, const char *index_prefix);
    std::vector<bool> read_nodes(const std::vector<uint32_t> &node_ids,
                                                   std::vector<T *> &coord_buffers,
                                                   std::vector<std::pair<uint32_t, uint32_t *>> &nbr_buffers,
                                                   std::vector<uint8_t *> *aisaq_buffers = nullptr);

    void calc_dist_by_ids(const T *query, const int64_t *ids, int64_t n, float *distances) override;

    void aisaq_get_vector_by_ids(const int64_t *ids, const int64_t n,
                                 T *const output_data);
    void aisaq_load_pq_cache(const std::string pq_compressed_vectors_path,
                             uint64_t pq_cache_size_bytes, uint32_t policy);
    bool get_rearranged_index();
    int aisaq_load(uint32_t num_threads, const char *index_prefix);
    int aisaq_load_from_separate_paths(uint32_t num_threads, const char *index_filepath,
                                       const char *pivots_filepath, const char *compressed_filepath);
    void use_medoids_data_as_centroids();
    
    // Public lookups own the returned code even if a new cache is published.
    std::unique_ptr<uint8_t[]> aisaq_pq_cache_lookup(uint32_t id);

    void get_entry_point_medoid(uint32_t &best_medoid, float &best_dist,
                                float *pq_dists, float *dist_scratch,
                                float *query_float);
    
    void updata_io_stats(QueryStats &stats, size_t count, uint64_t size_in_sectors);
    
    void prepare_search_results(std::vector<Neighbor> &full_retset,
                                const uint64_t k_search,
                                float *distances, int64_t *indices,
                                float query_norm, bool reranked = false);
    
    void rerank_candidate_list(std::vector<Neighbor> &full_retset, const uint64_t k_search,
                               char *sector_scratch, QueryStats *stats,
                               Timer &io_timer, IOContext &ctx, T *aligned_query_T);
    
    void aisaq_cached_beam_search(
        const T *query, const uint64_t k_search, const uint64_t l_search, int64_t *res_ids,
        float *res_dists, const uint64_t beam_width,
        const bool use_reorder_data = false, QueryStats *stats = nullptr,
        const knowhere::feder::diskann::FederResultUniq &feder = nullptr,
        const knowhere::BitsetView bitset_view = nullptr,
        const float filter_ratio_in = -1.0f,
        const struct diskann::aisaq_search_config *aisaq_search_config = nullptr);
    
    void load_cache_list(std::vector<uint32_t> &node_list);
    
    uint64_t get_n_chunks();
    
    uint32_t get_max_node_len();
    
    bool should_ignore_point(uint32_t id, float alpha, float& accumulative_alpha, const knowhere::BitsetView& bitset);
    
    int aisaq_load_rearrange_data(const char *index_prefix);
    // asynchronously collect the access frequency of each node in the graph
    void aisaq_async_generate_cache_list_from_sample_queries(std::string sample_bin,
                                                       uint64_t        l_search,
                                                       uint64_t        beamwidth,
                                                       uint64_t num_nodes_to_cache);
    /* AiSAQ node cache addition */
    uint8_t *_aisaq_node_cache_buf = nullptr;
    tsl::robin_map<uint32_t, uint8_t *> _aisaq_node_cache;
    /* AiSAQ pq vectors reader */
    std::unique_ptr<class AisaqPQReader> _aisaq_pq_vectors_reader;
    /* AiSAQ static pq cache */
    uint8_t *_aisaq_pq_vectors_cache_buf = nullptr;
    tsl::robin_map<uint32_t, uint8_t *> _aisaq_pq_vectors_cache_map;
    uint64_t _aisaq_pq_vectors_cache_count = 0;
    bool _aisaq_pq_vectors_cache_direct = true;
    /* AiSAQ rearranged index */
    bool _aisaq_rearranged_vectors = false; /* indicate whether index is reordered */
    std::unique_ptr<uint32_t[]> _aisaq_rearranged_vectors_map = nullptr;
    /* AiSAQ num of inline pq vectors */
    uint32_t _aisaq_inline_pq_vectors = 0;
    /* AiSAQ multiple entry points */
    std::unique_ptr<uint32_t[]> _aisaq_entry_points = nullptr;
    size_t _aisaq_num_entry_points = 0;
    std::unique_ptr<uint8_t[]> _aisaq_entry_points_pq_vectors_buff;
    /* medoids pq vectors */
    std::unique_ptr<uint8_t[]> _aisaq_medoids_pq_vectors_buff;
    
    bool _reorder_data_exists = false;
    
    std::string index_prefix;

 private:
    uint8_t *pq_cache_lookup_locked(uint32_t id);
    std::atomic<bool> init_started_{false};
    std::vector<int64_t> graph_ids(const int64_t *ids, int64_t n) const;
};
} // namespace diskann
#endif /* PQ_FLASH_AISAQ_INDEX_H */
