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

#ifndef DISKANN_CONFIG_H
#define DISKANN_CONFIG_H

#include "diskann_ssd_config.h"
#include "navigation_config.h"

namespace knowhere {

namespace {
constexpr const CFG_INT::value_type kDiskANNDefaultSearchListSizeForBuild = 100;
}  // namespace

class DiskANNConfig : public DiskANNSSDConfig {
 public:
    CFG_STRING quant_type;
    std::unique_ptr<NavigationConfig> navigation;

    KNOWHERE_DECLARE_CONFIG(DiskANNConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(quant_type)
            .description("navigation codec: build defaults to PQ; load reads the stored type, optionally constrained")
            .allow_empty_without_default()
            .for_train()
            .for_deserialize()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(max_degree)
            .description("the degree of the graph index.")
            .set_default(56)
            .set_range(1, 2048)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(search_cache_budget_gb_ratio)
            .description("the ratio of the size reserved for the search cache to the size of the raw data.")
            .set_default(0.1f)
            .set_range(0, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_train()
            .for_deserialize();
    }

    Status
    LoadSubConfig(const Json& json, PARAM_TYPE type, std::string* error) override {
        if (quant_type && (quant_type->empty() || ((type == PARAM_TYPE::TRAIN || type == PARAM_TYPE::STATIC) &&
                                                   !diskann::IsSupportedNavigationCodec(*quant_type))))
            return HandleError(error, "Unsupported DiskANN navigation codec: " + *quant_type, Status::invalid_args);
        if (type == PARAM_TYPE::TRAIN || type == PARAM_TYPE::STATIC)
            navigation = CreateNavigationConfig(quant_type.value_or("PQ"));
        return navigation ? navigation->Load(json, type, vec_field_size_gb.value_or(0), error) : Status::success;
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        if (param_type == PARAM_TYPE::TRAIN && !search_list_size.has_value()) {
            search_list_size = kDiskANNDefaultSearchListSizeForBuild;
        }
        return DiskANNSSDConfig::CheckAndAdjust(param_type, err_msg);
    }
};
}  // namespace knowhere
#endif /* DISKANN_CONFIG_H */
