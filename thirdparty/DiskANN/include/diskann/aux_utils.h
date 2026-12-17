// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#ifdef __APPLE__
#else
#include <malloc.h>
#endif

#include <unistd.h>

#include "cached_io.h"
#include "common_includes.h"
#include "diskann/index.h"
#include "diskann/navigation_runtime.h"
#include "tsl/robin_set.h"
#include "utils.h"
#include "diskann/defaults.h"
typedef int FileHandle;

namespace diskann {
  const size_t     MAX_PQ_TRAINING_SET_SIZE = 256000;
  const size_t     MAX_SAMPLE_POINTS_FOR_WARMUP = 100000;
  const double     PQ_TRAINING_SET_FRACTION = 0.1;
  const double     SPACE_FOR_CACHED_NODES_IN_GB = 0.25;
  const double     THRESHOLD_FOR_CACHING_IN_GB = 1.0;
  const uint32_t   NUM_NODES_TO_CACHE = 250000;
  const uint32_t   WARMUP_L = 20;
  const uint32_t   NUM_KMEANS_REPS = 12;

  template<typename T>
  class SSDGraphIndex;

  double get_memory_budget(const std::string &mem_budget_str);
  double get_memory_budget(double search_ram_budget_in_gb);
  void   add_new_file_to_single_index(std::string index_file,
                                      std::string new_file);

  double calculate_recall(unsigned num_queries, unsigned *gold_std,
                          float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or,
                          unsigned recall_at);

  double calculate_recall(unsigned num_queries, unsigned *gold_std,
                          float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or,
                          unsigned                        recall_at,
                          const tsl::robin_set<unsigned> &active_tags);

  double calculate_range_search_recall(
      unsigned num_queries, std::vector<std::vector<_u32>> &groundtruth,
      std::vector<std::vector<_u32>> &our_results);

  void read_idmap(const std::string &fname, std::vector<unsigned> &ivecs);

  template<typename T>
  T *load_warmup(const std::string &cache_warmup_file, uint64_t &warmup_num,
                 uint64_t warmup_dim, uint64_t warmup_aligned_dim);

  int merge_shards(const std::string &vamana_prefix,
                   const std::string &vamana_suffix,
                   const std::string &idmaps_prefix,
                   const std::string &idmaps_suffix, const _u64 nshards,
                   unsigned max_degree, const std::string &output_vamana,
                   const std::string &medoids_file,
                   const milvus::OpContext *op_context = nullptr);

  template<typename T>
  std::string preprocess_base_file(const std::string &infile,
                                   const std::string &indexPrefix,
                                   diskann::Metric   &distMetric);

  /* The entry point of the graph is used as the return value. If the graph
   * parameter cannot be generated successfully, it is set to -1.*/
  template<typename T>
  std::unique_ptr<diskann::Index<T>> build_merged_vamana_index(
      std::string base_file, bool ip_prepared, diskann::Metric _compareMetric,
      unsigned L, unsigned R, bool accelerate_build, bool shuffle_build,
      double sampling_rate, double ram_budget, std::string mem_index_path,
      std::string medoids_file, std::string centroids_file,
      const milvus::OpContext *op_context = nullptr);

  template<typename T>
  void generate_cache_list_from_graph(
      _u64 num_nodes_to_cache, unsigned R, const diskann::Metric compare_metric,
      const std::string &sample_file, const NavigationStore &navigation,
      const unsigned                            entry_point,
      const std::vector<std::vector<unsigned>> &graph,
      const std::string                        &cache_file,
      const milvus::OpContext                  *op_context = nullptr);

  template<typename T>
  uint32_t optimize_beamwidth(
      std::unique_ptr<diskann::SSDGraphIndex<T>> &_pFlashIndex, T *tuning_sample,
      _u64 tuning_sample_num, _u64 tuning_sample_aligned_dim, uint32_t L,
      uint32_t nthreads, uint32_t start_bw = 2);

  struct BuildConfig {
    std::string     data_file_path = "";
    std::string     index_file_path = "";
    diskann::Metric compare_metric = diskann::Metric::L2;
    // R (max degree)
    unsigned max_degree = 0;
    // L (indexing list size, better if >= R)
    unsigned search_list_size = 0;
    // M (memory limit while indexing)
    double index_mem_gb = 0.0;
    // B' (PQ dim for disk index: optional parameter for very
    // large dimensional data)
    uint32_t disk_pq_dims = 0;
    // reorder (set true to include full precision in data file:
    // optional paramter, use only when using disk PQ
    bool reorder = false;
    // accelerate the index build ~30% and lose ~1% recall
    bool accelerate_build = false;
    // the cached nodes number
    uint32_t num_nodes_to_cache = 0;
    // shuffle id to build index
    bool shuffle_build = false;
    // choose AiSAQ algorithm
    bool aisaq_mode = false;
    uint32_t inline_pq = 0;
    bool rearrange = false;
    int num_entry_points = 0;
    const milvus::OpContext *op_context = nullptr;
  };

  std::vector<std::string> CollectAllBuildArtifacts(
      const std::string &prefix, const NavigationStore &navigation);

  void CleanupBuildArtifacts(const std::string &prefix,
                             const NavigationStore &navigation);

  template<typename T>
  int build_disk_index(BuildConfig &config, NavigationStore &navigation);

  template <typename T>
  void create_aisaq_layout(const std::string base_file, const std::string mem_index_file, const std::string output_file,
                           const std::string reorder_data_file,
                           const std::string &index_prefix_path,
                           const diskann::Metric metric,
                           int inline_pq /* control num of inline pq: -1=none, 0=auto, others: num of pq vectors <= R */,
                           bool &rearrange /* enable vectors reaarangement */,
                           const milvus::OpContext *op_context = nullptr);
  
  template <typename T>
  void aisaq_calc_inline_layout(int inline_pq, uint32_t pq_compressed_nbytes, uint32_t max_degree, bool &rearrange,
                                uint32_t &inline_pq_vectors, uint64_t &max_node_len);

  template<typename T>
  void create_disk_layout(
      const std::string base_file, const std::string mem_index_file,
      const std::string output_file,
      const std::string reorder_data_file = std::string(""),
      const milvus::OpContext *op_context = nullptr);
}  // namespace diskann
