// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#pragma once

#include <map>
#include <string>
#include <unordered_map>

namespace knowhere {

using IndexType = std::string;
using IndexVersion = int32_t;

namespace IndexEnum {

constexpr const char* INVALID = "";

constexpr const char* INDEX_FAISS_BIN_IDMAP = "BIN_FLAT";
constexpr const char* INDEX_FAISS = "FAISS";
constexpr const char* INDEX_FAISS_BIN_IVFFLAT = "BIN_IVF_FLAT";

constexpr const char* INDEX_FAISS_IDMAP = "FLAT";
constexpr const char* INDEX_FAISS_IVFFLAT = "IVF_FLAT";
constexpr const char* INDEX_FAISS_IVFFLAT_CC = "IVF_FLAT_CC";
constexpr const char* INDEX_FAISS_IVFPQ = "IVF_PQ";
constexpr const char* INDEX_FAISS_SCANN = "SCANN";
constexpr const char* INDEX_FAISS_SCANN_DVR = "SCANN_DVR";
constexpr const char* INDEX_FAISS_IVFSQ8 = "IVF_SQ8";
constexpr const char* INDEX_FAISS_IVFSQ_CC = "IVF_SQ_CC";
constexpr const char* INDEX_FAISS_IVFRABITQ = "IVF_RABITQ";
constexpr const char* INDEX_FAISS_IVFRABITQ_FASTSCAN = "IVF_RABITQ_FASTSCAN";
constexpr const char* INDEX_FAISS_IVFTIEREDQ = "IVF_TIEREDQ";

constexpr const char* INDEX_FAISS_GPU_IDMAP = "GPU_FAISS_FLAT";
constexpr const char* INDEX_FAISS_GPU_IVFFLAT = "GPU_FAISS_IVF_FLAT";
constexpr const char* INDEX_FAISS_GPU_IVFPQ = "GPU_FAISS_IVF_PQ";
constexpr const char* INDEX_FAISS_GPU_IVFSQ8 = "GPU_FAISS_IVF_SQ8";

constexpr const char* INDEX_CUVS_BRUTEFORCE = "GPU_CUVS_BRUTE_FORCE";
constexpr const char* INDEX_CUVS_IVFFLAT = "GPU_CUVS_IVF_FLAT";
constexpr const char* INDEX_CUVS_IVFPQ = "GPU_CUVS_IVF_PQ";
constexpr const char* INDEX_CUVS_CAGRA = "GPU_CUVS_CAGRA";

constexpr const char* INDEX_GPU_BRUTEFORCE = "GPU_BRUTE_FORCE";
constexpr const char* INDEX_GPU_IVFFLAT = "GPU_IVF_FLAT";
constexpr const char* INDEX_GPU_IVFPQ = "GPU_IVF_PQ";
constexpr const char* INDEX_GPU_CAGRA = "GPU_CAGRA";

constexpr const char* INDEX_HNSW = "HNSW";
constexpr const char* INDEX_HNSW_SQ = "HNSW_SQ";
constexpr const char* INDEX_HNSW_PQ = "HNSW_PQ";
constexpr const char* INDEX_HNSW_PRQ = "HNSW_PRQ";
constexpr const char* INDEX_HNSW_RABITQ = "HNSW_RABITQ";

constexpr const char* INDEX_DISKANN = "DISKANN";
constexpr const char* INDEX_AISAQ = "AISAQ";
constexpr const char* INDEX_MINHASH_LSH = "MINHASH_LSH";

constexpr const char* INDEX_SVS_FLAT = "SVS_FLAT";
constexpr const char* INDEX_SVS_VAMANA = "SVS_VAMANA";
constexpr const char* INDEX_SVS_VAMANA_LVQ = "SVS_VAMANA_LVQ";
constexpr const char* INDEX_SVS_VAMANA_LEANVEC = "SVS_VAMANA_LEANVEC";
constexpr const char* INDEX_SVS_IVF = "SVS_IVF";
constexpr const char* INDEX_SVS_IVF_LEANVEC = "SVS_IVF_LEANVEC";

constexpr const char* INDEX_SPARSE_INVERTED_INDEX = "SPARSE_INVERTED_INDEX";
constexpr const char* INDEX_SPARSE_INVERTED_INDEX_TIERED = "SPARSE_INVERTED_INDEX_TIERED";
constexpr const char* INDEX_SPARSE_WAND = "SPARSE_WAND";
constexpr const char* INDEX_SPARSE_INVERTED_INDEX_CC = "SPARSE_INVERTED_INDEX_CC";
constexpr const char* INDEX_SPARSE_WAND_CC = "SPARSE_WAND_CC";

constexpr const char* INDEX_CARDINAL_TIERED = "CARDINAL_TIERED";
}  // namespace IndexEnum

namespace ClusterEnum {
constexpr const char* CLUSTER_KMEANS = "KMEANS";
}  // namespace ClusterEnum

namespace meta {
constexpr const char* INDEX_TYPE = "index_type";
constexpr const char* METRIC_TYPE = "metric_type";
constexpr const char* DATA_PATH = "data_path";
constexpr const char* INDEX_PREFIX = "index_prefix";
constexpr const char* INDEX_ENGINE_VERSION = "index_engine_version";
constexpr const char* RETRIEVE_FRIENDLY = "retrieve_friendly";
constexpr const char* DIM = "dim";
constexpr const char* TENSOR = "tensor";
constexpr const char* ROWS = "rows";
constexpr const char* NQ = "nq";
constexpr const char* IDS = "ids";
constexpr const char* DISTANCE = "distance";
constexpr const char* LIMS = "lims";
constexpr const char* TOPK = "k";
constexpr const char* RANGE_SEARCH_K = "range_search_k";
constexpr const char* RETAIN_ITERATOR_ORDER = "retain_iterator_order";
constexpr const char* RADIUS = "radius";
constexpr const char* RANGE_FILTER = "range_filter";
constexpr const char* INPUT_IDS = "input_ids";
constexpr const char* INPUT_BEG_ID = "input_begin_id";
constexpr const char* OUTPUT_TENSOR = "output_tensor";
constexpr const char* DEVICE_ID = "gpu_id";
constexpr const char* NUM_BUILD_THREAD = "num_build_thread";
constexpr const char* TRACE_VISIT = "trace_visit";
constexpr const char* JSON_INFO = "json_info";
constexpr const char* JSON_ID_SET = "json_id_set";
constexpr const char* TRACE_ID = "trace_id";
constexpr const char* SPAN_ID = "span_id";
constexpr const char* TRACE_FLAGS = "trace_flags";
constexpr const char* SCALAR_INFO = "scalar_info";
constexpr const char* MATERIALIZED_VIEW_SEARCH_INFO = "materialized_view_search_info";
constexpr const char* MATERIALIZED_VIEW_OPT_FIELDS_PATH = "opt_fields_path";
constexpr const char* MAX_EMPTY_RESULT_BUCKETS = "max_empty_result_buckets";
constexpr const char* BM25_K1 = "bm25_k1";
constexpr const char* BM25_B = "bm25_b";
// average document length
constexpr const char* BM25_AVGDL = "bm25_avgdl";
constexpr const char* DIM_MAX_SCORE_RATIO = "dim_max_score_ratio";

// emb list meta
constexpr const char* EMB_LIST_META = "EMB_LIST_META";
constexpr const char* EMB_LIST_OFFSET = "EMB_LIST_OFFSET";
constexpr const char* EMB_LIST_COUNT = "EMB_LIST_COUNT";
constexpr const char* EMB_LIST_RAW_INDEX = "EMB_LIST_RAW_INDEX";

// emb list strategy types
constexpr const char* EMB_LIST_STRATEGY_TOKENANN = "tokenann";
constexpr const char* EMB_LIST_STRATEGY_MUVERA = "muvera";
constexpr const char* EMB_LIST_STRATEGY_LEMUR = "lemur";
constexpr const char* EMB_LIST_STRATEGY_SIFTMAX = "siftmax";

// Representative query sample attached to a train DataSet, for OOD-aware training.
// The tensor is ALWAYS fp32, regardless of the index data type, and is borrowed rather than owned by the DataSet:
// the caller must keep it alive for the duration of the build. Keeping it fp32 lets it pass unconverted through
// IndexNodeDataMockWrapper for the fp16/bf16 index variants.
constexpr const char* TRAIN_QUERY_TENSOR = "train_query_tensor";
constexpr const char* TRAIN_QUERY_ROWS = "train_query_rows";
};  // namespace meta

namespace indexparam {
// IVF Params
constexpr const char* NPROBE = "nprobe";
constexpr const char* NLIST = "nlist";
constexpr const char* USE_ELKAN = "use_elkan";
constexpr const char* USE_SUPER_KMEANS = "use_super_kmeans";
constexpr const char* NBITS = "nbits";          // PQ/SQ
constexpr const char* M = "m";                  // PQ param for IVFPQ
constexpr const char* IVF_SQ_TYPE = "sq_type";  // SQ param for IVFSQ
constexpr const char* SSIZE = "ssize";
constexpr const char* REORDER_K = "reorder_k";
constexpr const char* WITH_RAW_DATA = "with_raw_data";
constexpr const char* ENSURE_TOPK_FULL = "ensure_topk_full";
constexpr const char* CODE_SIZE = "code_size";
constexpr const char* RAW_DATA_STORE_PREFIX = "raw_data_store_prefix";
constexpr const char* SUB_DIM = "sub_dim";
constexpr const char* REFINE = "refine";
constexpr const char* REFINE_TYPE = "refine_type";
constexpr const char* REFINE_K = "refine_k";
constexpr const char* REFINE_WITH_QUANT = "refine_with_quant";
constexpr const char* MRL_REFINE_RATIO = "mrl_refine_ratio";

// cuVS Params
constexpr const char* REFINE_RATIO = "refine_ratio";
constexpr const char* CACHE_DATASET_ON_DEVICE = "cache_dataset_on_device";

// cuVS-specific IVF Params
constexpr const char* KMEANS_N_ITERS = "kmeans_n_iters";
constexpr const char* KMEANS_TRAINSET_FRACTION = "kmeans_trainset_fraction";
constexpr const char* ADAPTIVE_CENTERS = "adaptive_centers";                              // IVF FLAT
constexpr const char* CODEBOOK_KIND = "codebook_kind";                                    // IVF PQ
constexpr const char* FORCE_RANDOM_ROTATION = "force_random_rotation";                    // IVF PQ
constexpr const char* CONSERVATIVE_MEMORY_ALLOCATION = "conservative_memory_allocation";  // IVF PQ
constexpr const char* LUT_DTYPE = "lut_dtype";                                            // IVF PQ
constexpr const char* INTERNAL_DISTANCE_DTYPE = "internal_distance_dtype";                // IVF PQ
constexpr const char* PREFERRED_SHMEM_CARVEOUT = "preferred_shmem_carveout";              // IVF PQ

// CAGRA Params
constexpr const char* INTERMEDIATE_GRAPH_DEGREE = "intermediate_graph_degree";
constexpr const char* GRAPH_DEGREE = "graph_degree";
constexpr const char* ITOPK_SIZE = "itopk_size";
constexpr const char* MAX_QUERIES = "max_queries";
constexpr const char* BUILD_ALGO = "build_algo";
constexpr const char* SEARCH_ALGO = "search_algo";
constexpr const char* TEAM_SIZE = "team_size";
constexpr const char* SEARCH_WIDTH = "search_width";
constexpr const char* NUM_RANDOM_SAMPLINGS = "num_random_samplings";
constexpr const char* MIN_ITERATIONS = "min_iterations";
constexpr const char* MAX_ITERATIONS = "max_iterations";
constexpr const char* THREAD_BLOCK_SIZE = "thread_block_size";
constexpr const char* HASHMAP_MODE = "hashmap_mode";
constexpr const char* HASHMAP_MIN_BITLEN = "hashmap_min_bitlen";
constexpr const char* HASHMAP_MAX_FILL_RATE = "hashmap_max_fill_rate";
constexpr const char* NN_DESCENT_NITER = "nn_descent_niter";
constexpr const char* ADAPT_FOR_CPU = "adapt_for_cpu";

// HNSW Params
constexpr const char* EFCONSTRUCTION = "efConstruction";
constexpr const char* PARTITION_KEY_ISOLATION_MIN_ROWS = "partition_key_isolation_min_rows";
constexpr const char* HNSW_M = "M";
constexpr const char* EF = "ef";
constexpr const char* OVERVIEW_LEVELS = "overview_levels";

// DISKANN Params
constexpr const char* MAX_DEGREE = "max_degree";
constexpr const char* PQ_CODE_BUDGET_GB = "pq_code_budget_gb";
constexpr const char* BUILD_DRAM_BUDGET_GB = "build_dram_budget_gb";
constexpr const char* BEAMWIDTH = "beamwidth";
constexpr const char* SEARCH_CACHE_BUDGET_GB = "search_cache_budget_gb";
constexpr const char* SEARCH_LIST_SIZE = "search_list_size";
constexpr const char* DISK_PQ_DIMS = "disk_pq_dims";

// AISAQ Params
constexpr const char* REARRANGE = "rearrange";
constexpr const char* NUM_ENTRY_POINTS = "num_entry_points";
constexpr const char* INLINE_PQ = "inline_pq";
constexpr const char* PQ_CACHE_SIZE = "pq_cache_size";
constexpr const char* PQ_READ_PAGE_CACHE_SIZE = "pq_read_page_cache_size";
constexpr const char* VECTORS_BEAMWIDTH = "vectors_beamwidth";

// SVS Params
constexpr const char* SVS_GRAPH_MAX_DEGREE = "svs_graph_max_degree";
constexpr const char* SVS_CONSTRUCTION_WINDOW_SIZE = "svs_construction_window_size";
constexpr const char* SVS_SEARCH_WINDOW_SIZE = "svs_search_window_size";
constexpr const char* SVS_SEARCH_BUFFER_CAPACITY = "svs_search_buffer_capacity";
constexpr const char* SVS_ALPHA = "svs_alpha";
constexpr const char* SVS_STORAGE_KIND = "svs_storage_kind";
constexpr const char* SVS_IS_STATIC = "svs_is_static";
constexpr const char* SVS_LEANVEC_DIM = "svs_leanvec_dim";
constexpr const char* SVS_LEANVEC_OOD = "svs_leanvec_ood";
constexpr const char* SVS_IVF_NLIST = "svs_ivf_nlist";
constexpr const char* SVS_IVF_NPROBE = "svs_ivf_nprobe";
constexpr const char* SVS_IVF_K_REORDER = "svs_ivf_k_reorder";

// FAISS additional Params
constexpr const char* HNSW_REFINE = "refine";
constexpr const char* HNSW_REFINE_K = "refine_k";
constexpr const char* HNSW_REFINE_TYPE = "refine_type";
constexpr const char* SQ_TYPE = "sq_type";  // for IVF_SQ and HNSW_SQ
constexpr const char* PRQ_NUM = "nrq";      // for PRQ, number of redisual quantizers

// Sparse Inverted Index Params
constexpr const char* INVERTED_INDEX_ALGO = "inverted_index_algo";
constexpr const char* DROP_RATIO_BUILD = "drop_ratio_build";
constexpr const char* DROP_RATIO_SEARCH = "drop_ratio_search";
constexpr const char* BULK_QUERY_NNZ_THRESHOLD = "bulk_query_nnz_threshold";
constexpr const char* SINDI_H2 = "sindi_h2";
constexpr const char* BM25_U8_MAX_OVERFLOW_RATIO = "bm25_u8_max_overflow_ratio";

// RaBitQ Params
constexpr const char* RABITQ_BITS = "rbq_bits";
constexpr const char* RABITQ_QUERY_BITS = "rbq_bits_query";

// TieredQ Params
constexpr const char* TIEREDQ_BITS = "tq_bits";
constexpr const char* TIEREDQ_MANIFOLDS = "tq_manifolds";

// minhash meta Params
constexpr const char* MH_ELEMENT_BIT_WIDTH = "mh_element_bit_width";
constexpr const char* MH_LSH_SEARCH_WITH_JACCARD = "mh_search_with_jaccard";
// minhash lsh index params
constexpr const char* MH_LSH_ALIGNED_BLOCK_SIZE = "mh_lsh_aligned_block_size";
constexpr const char* MH_LSH_BAND = "mh_lsh_band";
constexpr const char* MH_LSH_SHARED_BLOOM_FILTER = "mh_lsh_shared_bloom_filter";
constexpr const char* MH_LSH_BLOOM_FALSE_POSITIVE_RPOB = "mh_lsh_bloom_false_positive_prob";
constexpr const char* MH_LSH_HASH_CODE_IN_MEM = "mh_lsh_code_in_mem";
constexpr const char* MH_LSH_REFINE_K = "refine_k";
constexpr const char* MH_LSH_BATCH_SEARCH = "mh_lsh_batch_search";

// Emb List Index Params
constexpr const char* RETRIEVAL_ANN_RATIO = "retrieval_ann_ratio";
}  // namespace indexparam

using MetricType = std::string;

namespace metric {
constexpr const char* IP = "IP";
constexpr const char* L2 = "L2";
constexpr const char* COSINE = "COSINE";
constexpr const char* HAMMING = "HAMMING";
constexpr const char* JACCARD = "JACCARD";
constexpr const char* MHJACCARD = "MHJACCARD";
constexpr const char* SUBSTRUCTURE = "SUBSTRUCTURE";
constexpr const char* SUPERSTRUCTURE = "SUPERSTRUCTURE";
constexpr const char* BM25 = "BM25";
// emb list
constexpr const char* MAX_SIM = "MAX_SIM";  // same as MAX_SIM_COSINE
constexpr const char* MAX_SIM_COSINE = "MAX_SIM_COSINE";
constexpr const char* MAX_SIM_IP = "MAX_SIM_IP";
constexpr const char* MAX_SIM_L2 = "MAX_SIM_L2";
constexpr const char* MAX_SIM_HAMMING = "MAX_SIM_HAMMING";
constexpr const char* MAX_SIM_JACCARD = "MAX_SIM_JACCARD";
constexpr const char* DTW = "DTW";  // same as DTW_COSINE
constexpr const char* DTW_COSINE = "DTW_COSINE";
constexpr const char* DTW_IP = "DTW_IP";
constexpr const char* DTW_L2 = "DTW_L2";
constexpr const char* DTW_HAMMING = "DTW_HAMMING";
constexpr const char* DTW_JACCARD = "DTW_JACCARD";
}  // namespace metric

enum VecType {
    VECTOR_BINARY = 100,
    VECTOR_FLOAT = 101,
    VECTOR_FLOAT16 = 102,
    VECTOR_BFLOAT16 = 103,
    VECTOR_SPARSE_FLOAT = 104,
    VECTOR_INT8 = 105,
};  // keep the same value as milvus proto define

enum RefineType {
    DATA_VIEW = 0,
    UINT8_QUANT,
    FLOAT16_QUANT,
    BFLOAT16_QUANT,
};
}  // namespace knowhere
