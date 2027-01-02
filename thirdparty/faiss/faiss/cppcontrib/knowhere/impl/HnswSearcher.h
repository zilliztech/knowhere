// Copyright (C) 2019-2024 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License. You may obtain a copy of
// the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations under
// the License.

#pragma once

// standard headers
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <queue>
#include <type_traits>

// Faiss-specific headers
#include <faiss/Index.h>
#include <faiss/cppcontrib/knowhere/IndexHNSW.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissException.h>
#include <faiss/cppcontrib/knowhere/impl/HNSW.h>
#include <faiss/cppcontrib/knowhere/impl/ResultHandler.h>
#include <faiss/utils/ordered_key_value.h>

// Knowhere-specific headers
#include <faiss/cppcontrib/knowhere/impl/Neighbor.h>
#include <faiss/cppcontrib/knowhere/impl/HnswDistanceEvaluation.h>

namespace faiss {
namespace cppcontrib {
namespace knowhere {

namespace {

// whether to track statistics
constexpr bool track_hnsw_stats = true;

template <typename SelectorT, typename = void>
struct has_hop_batch_filter : std::false_type {};

template <typename SelectorT>
struct has_hop_batch_filter<
        SelectorT,
        std::void_t<
                decltype(std::declval<const SelectorT&>()
                                 .is_prescreened_rejected(idx_t{})),
                decltype(std::declval<const SelectorT&>().eval_batch64(
                        static_cast<const int32_t*>(nullptr),
                        size_t{},
                        uint64_t{}))>> : std::true_type {};

} // namespace

// Accomodates all the search logic and variables.
/// * DistanceComputerT is responsible for computing distances
/// * GraphVisitorT records visited edges
/// * VisitedT is responsible for tracking visited nodes
/// * FilterT is resposible for filtering unneeded nodes
/// * DistanceEvaluationT selects candidate evaluation via the compile-time
///   policy contract in HnswDistanceEvaluation.h (independent of traversal).
/// Interfaces of all templates are tweaked to accept standard Faiss structures
///   with dynamic dispatching. Custom Knowhere structures are also accepted.
template <
        typename DistanceComputerT,
        typename GraphVisitorT,
        typename VisitedT,
        typename FilterT,
        typename DistanceEvaluationT = DefaultHnswDistanceEvaluation>
struct v2_hnsw_searcher {
    using storage_idx_t = faiss::cppcontrib::knowhere::HNSW::storage_idx_t;
    using idx_t = faiss::idx_t;

    // hnsw structure.
    // the reference is not owned.
    const faiss::cppcontrib::knowhere::HNSW& hnsw;

    // computes distances. it already knows the query vector.
    // the reference is not owned.
    DistanceComputerT& qdis;

    // records visited edges.
    // the reference is not owned.
    GraphVisitorT& graph_visitor;

    // tracks the nodes that have been visited already.
    // the reference is not owned.
    VisitedT& visited_nodes;

    // a filter for disabled nodes.
    // the reference is not owned.
    const FilterT& filter;

    // parameter for the filtering
    const float kAlpha;

    // custom parameters of HNSW search.
    // the pointer is not owned.
    const faiss::cppcontrib::knowhere::SearchParametersHNSW* params;

    DistanceEvaluationT evaluation;

    //
    v2_hnsw_searcher(
            const faiss::cppcontrib::knowhere::HNSW& hnsw_,
            DistanceComputerT& qdis_,
            GraphVisitorT& graph_visitor_,
            VisitedT& visited_nodes_,
            const FilterT& filter_,
            const float kAlpha_,
            const faiss::cppcontrib::knowhere::SearchParametersHNSW* params_)
            : hnsw{hnsw_},
              qdis{qdis_},
              graph_visitor{graph_visitor_},
              visited_nodes{visited_nodes_},
              filter{filter_},
              kAlpha{kAlpha_},
              params{params_} {}

    v2_hnsw_searcher(const v2_hnsw_searcher&) = delete;
    v2_hnsw_searcher(v2_hnsw_searcher&&) = delete;
    v2_hnsw_searcher& operator=(const v2_hnsw_searcher&) = delete;
    v2_hnsw_searcher& operator=(v2_hnsw_searcher&&) = delete;

    // greedily update a nearest vector at a given level.
    // * the update starts from the value in 'nearest'.
    faiss::cppcontrib::knowhere::HNSWStats greedy_update_nearest(
            const int level,
            storage_idx_t& nearest,
            float& d_nearest) {
        faiss::cppcontrib::knowhere::HNSWStats stats;

        for (;;) {
            storage_idx_t prev_nearest = nearest;

            size_t begin = 0;
            size_t end = 0;
            hnsw.neighbor_range(nearest, level, &begin, &end);

            // prefetch and eval the size
            size_t count = 0;
            for (size_t i = begin; i < end; i++) {
                storage_idx_t v = hnsw.neighbors[i];
                if (v < 0) {
                    break;
                }

                // qdis.prefetch(v);
                count += 1;
            }

            // visit neighbors
            for (size_t i = begin; i < begin + count; i++) {
                storage_idx_t v = hnsw.neighbors[i];

                // compute the distance
                const float dis = qdis(v);

                // record a traversed edge
                graph_visitor.visit_edge(level, prev_nearest, nearest, dis);

                // check if an update is needed
                if (dis < d_nearest) {
                    nearest = v;
                    d_nearest = dis;
                }
            }

            // update stats
            if (track_hnsw_stats) {
                stats.ndis += count;
                stats.nhops += 1;
            }

            // we're done if there we no changes
            if (nearest == prev_nearest) {
                return stats;
            }
        }
    }

    // no loops, just check neighbors of a single node.
    template <typename FuncAddCandidate>
    faiss::cppcontrib::knowhere::HNSWStats evaluate_single_node(
            const idx_t node_id,
            const int level,
            float& accumulated_alpha,
            FuncAddCandidate func_add_candidate) {
        // // unused
        // bool do_dis_check = params ? params->check_relative_distance
        //                            : hnsw.check_relative_distance;

        faiss::cppcontrib::knowhere::HNSWStats stats;

        size_t begin = 0;
        size_t end = 0;
        hnsw.neighbor_range(node_id, level, &begin, &end);

        // todo: add prefetch
        size_t counter = 0;
        size_t saved_indices[4];
        int saved_statuses[4];

        size_t ndis = 0;
        auto accept_neighbor_status = [&](storage_idx_t v1, bool is_valid) {
            int status = knowhere::Neighbor::kValid;
            if (!is_valid) {
                // yes, disabled
                status = knowhere::Neighbor::kInvalid;

                // sometimes, disabled nodes are allowed to be used
                accumulated_alpha += kAlpha;
                if (accumulated_alpha < 1.0f) {
                    return;
                }

                accumulated_alpha -= 1.0f;
            }

            saved_indices[counter] = v1;
            saved_statuses[counter] = status;
            counter += 1;

            ndis += 1;

            if (counter == 4) {
                ndis += evaluation.compute(
                        qdis, saved_indices, saved_statuses, counter, level,
                        [&](size_t i, float distance) {
                            graph_visitor.visit_edge(level, node_id, saved_indices[i], distance);
                            func_add_candidate(knowhere::Neighbor(
                                    saved_indices[i], distance, saved_statuses[i]));
                        });

                counter = 0;
            }
        };

        if constexpr (has_hop_batch_filter<FilterT>::value) {
            size_t j = begin;
            bool stop = false;
            while (j < end && !stop) {
                int32_t hop_ids[64];
                size_t hop_count = 0;
                uint64_t active_mask = 0;

                for (; j < end && hop_count < 64; j++) {
                    const storage_idx_t v1 = hnsw.neighbors[j];
                    if (v1 < 0) {
                        stop = true;
                        break;
                    }
                    if (visited_nodes.get(v1)) {
                        graph_visitor.visit_edge(level, node_id, v1, -1);
                        continue;
                    }
                    visited_nodes.set(v1);
                    hop_ids[hop_count] = v1;
                    if (!filter.is_prescreened_rejected(v1)) {
                        active_mask |= (uint64_t{1} << hop_count);
                    }
                    hop_count += 1;
                }

                const uint64_t accepted_mask = (active_mask != 0)
                        ? filter.eval_batch64(hop_ids, hop_count, active_mask)
                        : uint64_t{0};
                for (size_t lane = 0; lane < hop_count; ++lane) {
                    const bool is_valid = ((accepted_mask >> lane) & 1ULL) != 0;
                    accept_neighbor_status(hop_ids[lane], is_valid);
                }
            }
        } else {
            for (size_t j = begin; j < end; j++) {
                const storage_idx_t v1 = hnsw.neighbors[j];

                if (v1 < 0) {
                    // no more neighbors
                    break;
                }

                // already visited?
                if (visited_nodes.get(v1)) {
                    // yes, visited.
                    graph_visitor.visit_edge(level, node_id, v1, -1);
                    continue;
                }

                // not visited. mark as visited.
                visited_nodes.set(v1);

                accept_neighbor_status(v1, filter.is_member(v1));
            }
        }

        // Evaluate the remaining candidates with the same policy.
        ndis += evaluation.compute(
                qdis, saved_indices, saved_statuses, counter, level,
                [&](size_t i, float distance) {
                    graph_visitor.visit_edge(level, node_id, saved_indices[i], distance);
                    func_add_candidate(knowhere::Neighbor(
                            saved_indices[i], distance, saved_statuses[i]));
                });

        if (track_hnsw_stats) {
            stats.ndis = ndis;
            stats.nhops = 1;
        }
        // done
        return stats;
    }

    // perform the search on a given level.
    // it is assumed that retset is initialized and contains the initial nodes.
    faiss::cppcontrib::knowhere::HNSWStats search_on_a_level(
            knowhere::NeighborSetDoublePopList& retset,
            const int level,
            knowhere::IteratorMinHeap* const __restrict disqualified = nullptr,
            const float initial_accumulated_alpha = 1.0f) {
        faiss::cppcontrib::knowhere::HNSWStats stats;

        //
        float accumulated_alpha = initial_accumulated_alpha;

        // what to do with a accepted candidate
        auto add_search_candidate = [&](const knowhere::Neighbor n) {
            return retset.insert(n, disqualified);
        };

        // iterate while possible
        while (retset.has_next()) {
            // get a node to be processed
            const knowhere::Neighbor neighbor = retset.pop();

            // analyze its neighbors
            faiss::cppcontrib::knowhere::HNSWStats local_stats = evaluate_single_node(
                    neighbor.id,
                    level,
                    accumulated_alpha,
                    add_search_candidate);

            // update stats
            if (track_hnsw_stats) {
                stats.combine(local_stats);
            }
        }

        if (disqualified) {
            retset.save_pending(*disqualified);
        }
        // done
        return stats;
    }

    // traverse down to the level 0
    faiss::cppcontrib::knowhere::HNSWStats greedy_search_top_levels(
            storage_idx_t& nearest,
            float& d_nearest) {
        faiss::cppcontrib::knowhere::HNSWStats stats;

        // iterate through upper levels
        for (int level = hnsw.max_level; level >= 1; level--) {
            // update the visitor
            graph_visitor.visit_level(level);

            // alter the value of 'nearest'
            faiss::cppcontrib::knowhere::HNSWStats local_stats =
                    greedy_update_nearest(level, nearest, d_nearest);

            // update stats
            if (track_hnsw_stats) {
                stats.combine(local_stats);
            }
        }

        return stats;
    }

    // perform the search.
    faiss::cppcontrib::knowhere::HNSWStats search(
            const idx_t k,
            float* __restrict distances,
            idx_t* __restrict labels) {
        faiss::cppcontrib::knowhere::HNSWStats stats;

        // is the graph empty?
        if (hnsw.entry_point == -1) {
            return stats;
        }

        // grab some needed parameters
        const int efSearch = params ? params->efSearch : hnsw.efSearch;

        evaluation.begin(static_cast<size_t>(k));

        // yes.
        // greedy search on upper levels.

        // initialize the starting point.
        storage_idx_t nearest = hnsw.entry_point;
        float d_nearest = qdis(nearest);

        // iterate through upper levels
        auto bottom_levels_stats = greedy_search_top_levels(nearest, d_nearest);

        // update stats
        if (track_hnsw_stats) {
            stats.combine(bottom_levels_stats);
        }

        // level 0 search

        // update the visitor
        graph_visitor.visit_level(0);

        // initialize the container for candidates
        const idx_t n_candidates = std::max((idx_t)efSearch, k);
        knowhere::NeighborSetDoublePopList retset(n_candidates);

        // initialize retset with a single 'nearest' point
        {
            const bool nearest_valid = filter.is_member(nearest);
            const auto nearest_status = nearest_valid
                    ? knowhere::Neighbor::kValid
                    : knowhere::Neighbor::kInvalid;
            retset.insert(knowhere::Neighbor(nearest, d_nearest, nearest_status));

            visited_nodes[nearest] = true;
            evaluation.record(d_nearest, nearest_status);
        }

        // perform the search of the level 0.
        faiss::cppcontrib::knowhere::HNSWStats local_stats = search_on_a_level(retset, 0);

        // todo: switch to brute-force in case of (retset.size() < k)

        // populate the result
        const idx_t len = std::min((idx_t)retset.size(), k);
        for (idx_t i = 0; i < len; i++) {
            distances[i] = retset[i].distance;
            labels[i] = (idx_t)retset[i].id;
        }
        if (len < k) {
            for (idx_t idx = len; idx < k; idx++) {
                labels[idx] = -1;
                distances[idx] = std::numeric_limits<float>::max();
            }
        }
        // update stats
        if (track_hnsw_stats) {
            stats.combine(local_stats);
        }

        // done
        return stats;
    }

    faiss::cppcontrib::knowhere::HNSWStats range_search(
            const float radius,
            typename faiss::cppcontrib::knowhere::RangeSearchBlockResultHandler<
                    faiss::CMax<float, int64_t>>::
                    SingleResultHandler* const __restrict rres) {
        faiss::cppcontrib::knowhere::HNSWStats stats;

        // is the graph empty?
        if (hnsw.entry_point == -1) {
            return stats;
        }

        // grab some needed parameters
        const int efSearch = params ? params->efSearch : hnsw.efSearch;

        // yes.
        // greedy search on upper levels.

        // initialize the starting point.
        storage_idx_t nearest = hnsw.entry_point;
        float d_nearest = qdis(nearest);

        // iterate through upper levels
        auto bottom_levels_stats = greedy_search_top_levels(nearest, d_nearest);

        // update stats
        if (track_hnsw_stats) {
            stats.combine(bottom_levels_stats);
        }

        // level 0 search

        // update the visitor
        graph_visitor.visit_level(0);

        // initialize the container for candidates
        const idx_t n_candidates = efSearch;
        knowhere::NeighborSetDoublePopList retset(n_candidates);

        // initialize retset with a single 'nearest' point
        {
            if (!filter.is_member(nearest)) {
                retset.insert(knowhere::Neighbor(
                        nearest, d_nearest, knowhere::Neighbor::kInvalid));
            } else {
                retset.insert(knowhere::Neighbor(
                        nearest, d_nearest, knowhere::Neighbor::kValid));
            }

            visited_nodes[nearest] = true;
        }

        // perform the search of the level 0.
        faiss::cppcontrib::knowhere::HNSWStats local_stats = search_on_a_level(retset, 0);

        // update stats
        if (track_hnsw_stats) {
            stats.combine(local_stats);
        }

        // select candidates that match our criteria
        faiss::cppcontrib::knowhere::HNSWStats pick_stats;

        visited_nodes.clear();

        std::queue<std::pair<float, int64_t>> radius_queue;
        for (size_t i = retset.size(); (i--) > 0;) {
            const auto candidate = retset[i];
            if (candidate.distance < radius) {
                radius_queue.push({candidate.distance, candidate.id});
                rres->add_result(candidate.distance, candidate.id);

                visited_nodes[candidate.id] = true;
            }
        }

        while (!radius_queue.empty()) {
            auto current = radius_queue.front();
            radius_queue.pop();

            size_t id_begin = 0;
            size_t id_end = 0;
            hnsw.neighbor_range(current.second, 0, &id_begin, &id_end);

            for (size_t id = id_begin; id < id_end; id++) {
                const auto ngb = hnsw.neighbors[id];
                if (ngb == -1) {
                    break;
                }

                if (visited_nodes[ngb]) {
                    continue;
                }

                visited_nodes[ngb] = true;

                if (filter.is_member(ngb)) {
                    const float dis = qdis(ngb);
                    if (dis < radius) {
                        radius_queue.push({dis, ngb});
                        rres->add_result(dis, ngb);
                    }

                    if (track_hnsw_stats) {
                        pick_stats.ndis += 1;
                    }
                }
            }
        }

        // update stats
        if (track_hnsw_stats) {
            stats.combine(pick_stats);
        }

        return stats;
    }
};

} // namespace knowhere
} // namespace cppcontrib
} // namespace faiss
