// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_
#define SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_

#include <limits>

#include "knowhere/config.h"

namespace knowhere {

class KmeansConfig : public BaseConfig {
 public:
    CFG_INT num_clusters;
    CFG_INT num_iter;
    CFG_INT max_iter;
    CFG_INT random_state;
    CFG_INT compaction_max_rows;
    CFG_FLOAT compaction_min_rows_ratio;

    KNOWHERE_DECLARE_CONFIG(KmeansConfig) {
        // Leave metric_type unset by default so Assign(dataset, json) inherits the trained metric when omitted,
        // while Train() defaults an omitted metric_type to L2.
        metric_type.reset();
        KNOWHERE_CONFIG_DECLARE_FIELD(metric_type)
            .allow_empty_without_default()
            .description("metric type for clustering (L2, IP, COSINE); defaults to L2 in Train")
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_build_thread)
            .description("number of build threads for clustering (0 uses the default)")
            .allow_empty_without_default()
            .set_range(0, 2048)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_clusters)
            .description("the number of clusters")
            .set_default(48)
            .set_range(0, std::numeric_limits<CFG_INT::value_type>::max())
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_iter)
            .description("The number training iterations")
            .set_default(12)
            .set_range(1, 1000)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(max_iter)
            .description("max iterations of kmeans clustering")
            .allow_empty_without_default()
            .set_range(1, 1000)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(random_state)
            .description("random state of kmeans clustering")
            .allow_empty_without_default()
            .set_range(0, std::numeric_limits<CFG_INT::value_type>::max())
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(compaction_max_rows)
            .description("target max rows per compaction group")
            .set_default(0)
            .set_range(0, std::numeric_limits<CFG_INT::value_type>::max())
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(compaction_min_rows_ratio)
            .description("minimum row ratio before merging tail compaction groups")
            .set_default(0.8f)
            .set_range(0.0f, 1.0f)
            .for_cluster();
    }
};

}  // namespace knowhere

#endif /* SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_ */
