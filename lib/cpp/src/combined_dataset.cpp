module;

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/join/join.hpp>
#include <cudf/join/sort_merge_join.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_uvector.hpp>
#include <thrust/device_ptr.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

module combined_dataset;

namespace combined_dataset {
namespace {

using Clock = std::chrono::steady_clock;
using Names = std::vector<std::string>;

struct Frame {
    std::unique_ptr<cudf::table> table;
    Names names;
};

const Names kInputColumns{
    "event_number", "cellID", "x", "y", "z", "x_local", "y_local", "z_local",
    "x_trans", "y_trans", "z_trans", "energy", "earliest_contribution_time",
    "incoming_momentum", "incoming_momentum_bin", "incoming_theta", "incoming_phi"};

const Names kCoordinateColumns{
    "cellID", "x", "y", "z", "x_local", "y_local", "z_local",
    "x_trans", "y_trans", "z_trans"};

const Names kOutputColumns{
    "event_number", "overlap", "cellID", "x", "y", "z", "x_local", "y_local",
    "z_local", "x_trans", "y_trans", "z_trans", "energy", "particle_origin",
    "source_event_A", "source_event_B",
    "earliest_contribution_time_A", "earliest_contribution_time_B",
    "incoming_momentum_A", "incoming_momentum_B", "incoming_momentum_bin_A",
    "incoming_momentum_bin_B", "incoming_theta_A", "incoming_theta_B",
    "incoming_phi_A", "incoming_phi_B"};

void log(std::string_view message, Clock::time_point start)
{
    const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << '[' << elapsed << " s] " << message << std::endl;
}

void log_gpu_memory(std::string_view label, Clock::time_point start)
{
    std::size_t free_bytes{};
    std::size_t total_bytes{};
    const auto status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess) {
        log(std::string{label} + ": GPU memory query failed: " +
                cudaGetErrorString(status),
            start);
        return;
    }
    const auto used_mib = (total_bytes - free_bytes) / (1024U * 1024U);
    const auto total_mib = total_bytes / (1024U * 1024U);
    log(std::string{label} + ": GPU memory " + std::to_string(used_mib) + "/" +
            std::to_string(total_mib) + " MiB used",
        start);
}

cudf::column_view col(const Frame& frame, std::string_view name)
{
    const auto it = std::find(frame.names.begin(), frame.names.end(), name);
    if (it == frame.names.end()) {
        throw std::runtime_error("Required column is missing: " + std::string{name});
    }
    return frame.table->view().column(static_cast<cudf::size_type>(it - frame.names.begin()));
}

cudf::table_view view_columns(const Frame& frame, const Names& names)
{
    std::vector<cudf::column_view> views;
    views.reserve(names.size());
    for (const auto& name : names) {
        views.push_back(col(frame, name));
    }
    return cudf::table_view{views};
}

Frame select_columns(const Frame& frame, const Names& names)
{
    return {std::make_unique<cudf::table>(view_columns(frame, names)), names};
}

Frame from_columns(std::vector<std::unique_ptr<cudf::column>> columns, Names names)
{
    return {std::make_unique<cudf::table>(std::move(columns)), std::move(names)};
}

Frame append_column(Frame frame, std::unique_ptr<cudf::column> column, std::string name)
{
    auto columns = std::vector<std::unique_ptr<cudf::column>>{};
    columns.reserve(frame.names.size() + 1);
    for (cudf::size_type i = 0; i < frame.table->num_columns(); ++i) {
        columns.push_back(std::make_unique<cudf::column>(frame.table->get_column(i)));
    }
    columns.push_back(std::move(column));
    frame.names.push_back(std::move(name));
    frame.table = std::make_unique<cudf::table>(std::move(columns));
    return frame;
}

Frame gather_frame(const Frame& frame, cudf::column_view map)
{
    return {cudf::gather(frame.table->view(), map, cudf::out_of_bounds_policy::NULLIFY),
            frame.names};
}

Frame filter_frame(const Frame& frame, cudf::column_view mask)
{
    return {cudf::apply_boolean_mask(frame.table->view(), mask), frame.names};
}

Frame concat_frames(const std::vector<Frame>& frames)
{
    if (frames.empty()) {
        throw std::runtime_error("Cannot concatenate an empty list of tables.");
    }
    std::vector<cudf::table_view> views;
    views.reserve(frames.size());
    for (const auto& frame : frames) {
        views.push_back(frame.table->view());
    }
    return {cudf::concatenate(views), frames.front().names};
}

Frame empty_like(const Frame& frame)
{
    const auto slices = cudf::slice(frame.table->view(), {0, 0});
    return {std::make_unique<cudf::table>(slices.front()), frame.names};
}

Frame make_index_column(std::vector<std::int32_t> const& host_values)
{
    rmm::device_uvector<std::int32_t> values(host_values.size(), cudf::get_default_stream());
    if (!host_values.empty()) {
        const auto status = cudaMemcpyAsync(thrust::raw_pointer_cast(values.data()),
                                            host_values.data(),
                                            host_values.size() * sizeof(std::int32_t),
                                            cudaMemcpyHostToDevice,
                                            cudf::get_default_stream().value());
        if (status != cudaSuccess) {
            throw std::runtime_error("Failed to transfer sample indices to the GPU: " +
                                     std::string{cudaGetErrorString(status)});
        }
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::make_unique<cudf::column>(
        std::move(values), rmm::device_buffer{}, 0));
    return from_columns(std::move(columns), {"index"});
}

Frame wrap_index_vector(rmm::device_uvector<cudf::size_type>&& values)
{
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::make_unique<cudf::column>(
        std::move(values), rmm::device_buffer{}, 0));
    return from_columns(std::move(columns), {"index"});
}

Frame make_pair_table(cudf::column_view left,
                      cudf::column_view right,
                      cudf::binary_operator order_op = cudf::binary_operator::LESS)
{
    auto left_first =
        cudf::binary_operation(left, right, order_op, cudf::data_type{cudf::type_id::BOOL8});
    auto first = cudf::copy_if_else(left, right, left_first->view());
    auto second = cudf::copy_if_else(right, left, left_first->view());
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(first));
    columns.push_back(std::move(second));
    return from_columns(std::move(columns), {"event_A", "event_B"});
}

Frame assign_event_ids(Frame pairs, std::int64_t first_id)
{
    cudf::numeric_scalar<std::int64_t> init{first_id};
    cudf::numeric_scalar<std::int64_t> step{1};
    const auto rows = pairs.table->num_rows();
    return append_column(std::move(pairs),
                         cudf::sequence(rows, init, step),
                         "new_event_id");
}

Frame pair_filter_by_bin(const Frame& pairs, cudf::column_view bin, std::int32_t value)
{
    cudf::numeric_scalar<std::int32_t> scalar{value};
    auto mask = cudf::binary_operation(bin,
                                       scalar,
                                       cudf::binary_operator::EQUAL,
                                       cudf::data_type{cudf::type_id::BOOL8});
    return filter_frame(pairs, mask->view());
}

std::pair<Frame, Frame> inner_join_gather(const Frame& left,
                                         cudf::table_view left_keys,
                                         const Frame& right,
                                         cudf::table_view right_keys)
{
    auto [left_indices, right_indices] = cudf::inner_join(left_keys, right_keys);
    auto left_map = wrap_index_vector(std::move(*left_indices));
    auto right_map = wrap_index_vector(std::move(*right_indices));
    return {gather_frame(left, col(left_map, "index")),
            gather_frame(right, col(right_map, "index"))};
}

Frame group_count(const Frame& keys,
                  cudf::column_view count_values,
                  Names key_names,
                  std::string count_name)
{
    cudf::groupby::groupby groups{keys.table->view()};
    cudf::groupby::aggregation_request request;
    request.values = count_values;
    request.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
    std::vector<cudf::groupby::aggregation_request> requests;
    requests.push_back(std::move(request));
    auto [group_keys, results] = groups.aggregate(requests);
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (cudf::size_type i = 0; i < group_keys->num_columns(); ++i) {
        columns.push_back(cudf::cast(
            group_keys->get_column(i), cudf::data_type{cudf::type_id::INT32}));
    }
    columns.push_back(cudf::cast(results.front().results.front()->view(),
                                 cudf::data_type{cudf::type_id::INT64}));
    key_names.push_back(std::move(count_name));
    return from_columns(std::move(columns), std::move(key_names));
}

Frame group_sum(const Frame& keys,
                cudf::column_view sum_values,
                Names key_names,
                std::string sum_name)
{
    cudf::groupby::groupby groups{keys.table->view()};
    cudf::groupby::aggregation_request request;
    request.values = sum_values;
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    std::vector<cudf::groupby::aggregation_request> requests;
    requests.push_back(std::move(request));
    auto [group_keys, results] = groups.aggregate(requests);
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (cudf::size_type i = 0; i < group_keys->num_columns(); ++i) {
        columns.push_back(cudf::cast(
            group_keys->get_column(i), cudf::data_type{cudf::type_id::INT32}));
    }
    columns.push_back(cudf::cast(results.front().results.front()->view(),
                                 cudf::data_type{cudf::type_id::INT64}));
    key_names.push_back(std::move(sum_name));
    return from_columns(std::move(columns), std::move(key_names));
}

Frame join_append(const Frame& left,
                  std::string_view left_key,
                  const Frame& right,
                  std::string_view right_key,
                  const Names& append_names)
{
    auto [left_rows, right_rows] = inner_join_gather(
        left,
        cudf::table_view{std::vector<cudf::column_view>{col(left, left_key)}},
        right,
        cudf::table_view{std::vector<cudf::column_view>{col(right, right_key)}});
    std::vector<std::unique_ptr<cudf::column>> columns;
    Names names = left_rows.names;
    for (cudf::size_type i = 0; i < left_rows.table->num_columns(); ++i) {
        columns.push_back(std::make_unique<cudf::column>(left_rows.table->get_column(i)));
    }
    for (const auto& name : append_names) {
        columns.push_back(std::make_unique<cudf::column>(col(right_rows, name)));
        names.push_back(name);
    }
    return from_columns(std::move(columns), std::move(names));
}

Frame make_overlap_pairs(const Frame& input, Clock::time_point start)
{
    const auto n_hits = input.table->num_rows();
    auto event_cells = select_columns(input, {"event_number", "cellID"});
    event_cells.table = cudf::distinct(
        event_cells.table->view(), {0, 1}, cudf::duplicate_keep_option::KEEP_FIRST);
    log("Unique (event_number, cellID) hits: " +
            std::to_string(event_cells.table->num_rows()) + " from " + std::to_string(n_hits) +
            " rows",
        start);

    auto events = select_columns(input, {"event_number"});
    events.table =
        cudf::stable_distinct(events.table->view(), {0}, cudf::duplicate_keep_option::KEEP_FIRST);
    if (events.table->num_rows() < 2) {
        throw std::runtime_error("At least two distinct events are required.");
    }
    cudf::numeric_scalar<std::int32_t> zero{0};
    cudf::numeric_scalar<std::int32_t> one{1};
    auto event_index = cudf::sequence(events.table->num_rows(), zero, one);
    events = append_column(std::move(events), std::move(event_index), "event_index");
    log("Distinct source events: " + std::to_string(events.table->num_rows()), start);

    auto [membership_events, membership_indices] = inner_join_gather(
        event_cells,
        cudf::table_view{std::vector<cudf::column_view>{col(event_cells, "event_number")}},
        events,
        cudf::table_view{std::vector<cudf::column_view>{col(events, "event_number")}});
    std::vector<std::unique_ptr<cudf::column>> membership_columns;
    membership_columns.push_back(std::make_unique<cudf::column>(
        col(membership_events, "cellID")));
    membership_columns.push_back(std::make_unique<cudf::column>(
        col(membership_indices, "event_index")));
    auto indexed_memberships = from_columns(
        std::move(membership_columns), {"cellID", "event_index"});
    auto event_index_keys = select_columns(indexed_memberships, {"event_index"});
    auto size_by_event = group_count(event_index_keys,
                                     col(indexed_memberships, "cellID"),
                                     {"event_index"},
                                     "n_cells");

    auto cell_keys =
        cudf::table_view{std::vector<cudf::column_view>{col(indexed_memberships, "cellID")}};
    cudf::sort_merge_join cell_join{cell_keys, cudf::sorted::NO, cudf::null_equality::UNEQUAL};
    auto match_context = cell_join.inner_join_match_context(cell_keys, cudf::sorted::NO);
    const auto membership_count = indexed_memberships.table->num_rows();
    std::vector<cudf::size_type> host_match_counts(static_cast<std::size_t>(membership_count));
    auto stream = cudf::get_default_stream();
    const auto copy_status = cudaMemcpyAsync(
        host_match_counts.data(),
        thrust::raw_pointer_cast(match_context._match_counts->data()),
        host_match_counts.size() * sizeof(cudf::size_type),
        cudaMemcpyDeviceToHost,
        stream.value());
    if (copy_status != cudaSuccess) {
        throw std::runtime_error("Failed to read join partition sizes: " +
                                 std::string{cudaGetErrorString(copy_status)});
    }
    const auto sync_status = cudaStreamSynchronize(stream.value());
    if (sync_status != cudaSuccess) {
        throw std::runtime_error("Failed to synchronize join partition sizes: " +
                                 std::string{cudaGetErrorString(sync_status)});
    }
    constexpr std::uint64_t kJoinRowsPerPartition = 8'000'000;
    constexpr std::size_t kPartialRowsBeforeCompaction = 20'000'000;
    std::uint64_t estimated_join_rows{};
    for (const auto count : host_match_counts) {
        estimated_join_rows += static_cast<std::uint64_t>(count);
    }
    log("Estimated ordered cell-join rows: " + std::to_string(estimated_join_rows), start);
    std::vector<Frame> partial_pairs;
    std::size_t pending_rows{};
    std::optional<Frame> compacted_pairs;
    auto compact = [&]() {
        if (partial_pairs.empty()) {
            return;
        }
        log("Compacting " + std::to_string(pending_rows) +
                " partial pair counts across " + std::to_string(partial_pairs.size()) +
                " join partitions",
            start);
        auto pending = concat_frames(partial_pairs);
        partial_pairs.clear();
        pending_rows = 0;
        Frame input_pairs;
        if (compacted_pairs.has_value()) {
            std::vector<Frame> pieces;
            pieces.push_back(std::move(*compacted_pairs));
            pieces.push_back(std::move(pending));
            input_pairs = concat_frames(pieces);
        } else {
            input_pairs = std::move(pending);
        }
        auto pair_keys = select_columns(input_pairs, {"index_A", "index_B"});
        compacted_pairs = group_sum(pair_keys,
                                    col(input_pairs, "intersection"),
                                    {"index_A", "index_B"},
                                    "intersection");
    };
    auto process_partition = [&](cudf::size_type first, cudf::size_type last) {
        cudf::join_partition_context partition{
            std::move(match_context), first, last};
        auto [left_matches, right_matches] = cell_join.partitioned_inner_join(partition);
        match_context = std::move(partition.left_table_context);
        auto left_rows = wrap_index_vector(std::move(*left_matches));
        auto right_rows = wrap_index_vector(std::move(*right_matches));
        auto event_index_view =
            cudf::table_view{std::vector<cudf::column_view>{
                col(indexed_memberships, "event_index")}};
        auto left_events =
            cudf::gather(event_index_view, col(left_rows, "index"));
        auto right_events =
            cudf::gather(event_index_view, col(right_rows, "index"));
        auto left = left_events->get_column(0).view();
        auto right = right_events->get_column(0).view();
        auto upper = cudf::binary_operation(
            left, right, cudf::binary_operator::LESS, cudf::data_type{cudf::type_id::BOOL8});
        std::vector<std::unique_ptr<cudf::column>> pair_columns;
        pair_columns.push_back(cudf::copy_if_else(left, right, upper->view()));
        pair_columns.push_back(cudf::copy_if_else(right, left, upper->view()));
        auto raw_pairs = filter_frame(
            from_columns(std::move(pair_columns), {"index_A", "index_B"}), upper->view());
        if (raw_pairs.table->num_rows() == 0) {
            return;
        }
        auto partial = group_count(
            raw_pairs, col(raw_pairs, "index_A"), {"index_A", "index_B"}, "intersection");
        pending_rows += static_cast<std::size_t>(partial.table->num_rows());
        partial_pairs.push_back(std::move(partial));
        if (pending_rows >= kPartialRowsBeforeCompaction) {
            compact();
        }
    };
    cudf::size_type partition_start{};
    std::uint64_t partition_rows{};
    std::size_t partition_count{};
    for (cudf::size_type row = 0; row < membership_count; ++row) {
        partition_rows += static_cast<std::uint64_t>(
            host_match_counts[static_cast<std::size_t>(row)]);
        if (partition_rows >= kJoinRowsPerPartition) {
            process_partition(partition_start, row + 1);
            partition_start = row + 1;
            partition_rows = 0;
            ++partition_count;
        }
    }
    if (partition_start < membership_count) {
        process_partition(partition_start, membership_count);
        ++partition_count;
    }
    compact();
    if (!compacted_pairs.has_value()) {
        std::vector<std::unique_ptr<cudf::column>> empty_columns;
        empty_columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, 0));
        empty_columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, 0));
        empty_columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, 0));
        compacted_pairs =
            from_columns(std::move(empty_columns), {"index_A", "index_B", "intersection"});
    }
    log("Processed " + std::to_string(partition_count) +
            " cell-join partitions; unique positive-overlap event pairs: " +
            std::to_string(compacted_pairs->table->num_rows()),
        start);
    log_gpu_memory("After event/cell join", start);

    auto intersections = std::move(*compacted_pairs);

    auto size_left = join_append(intersections,
                                 "index_A",
                                 size_by_event,
                                 "event_index",
                                 {"n_cells"});
    size_left.names.back() = "n_A";
    auto size_both = join_append(size_left,
                                 "index_B",
                                 size_by_event,
                                 "event_index",
                                 {"n_cells"});
    size_both.names.back() = "n_B";

    auto denom0 = cudf::binary_operation(
        col(size_both, "n_A"),
        col(size_both, "n_B"),
        cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::INT64});
    auto denom = cudf::binary_operation(
        denom0->view(),
        col(size_both, "intersection"),
        cudf::binary_operator::SUB,
        cudf::data_type{cudf::type_id::INT64});
    auto scaled_intersection = cudf::binary_operation(
        col(size_both, "intersection"),
        cudf::numeric_scalar<std::int64_t>{10},
        cudf::binary_operator::MUL,
        cudf::data_type{cudf::type_id::INT64});
    auto whole_tens = cudf::binary_operation(
        scaled_intersection->view(),
        denom->view(),
        cudf::binary_operator::FLOOR_DIV,
        cudf::data_type{cudf::type_id::INT64});
    auto remainder = cudf::binary_operation(
        scaled_intersection->view(),
        denom->view(),
        cudf::binary_operator::MOD,
        cudf::data_type{cudf::type_id::INT64});
    auto has_remainder = cudf::binary_operation(
        remainder->view(),
        cudf::numeric_scalar<std::int64_t>{0},
        cudf::binary_operator::NOT_EQUAL,
        cudf::data_type{cudf::type_id::BOOL8});
    auto has_remainder_int =
        cudf::cast(has_remainder->view(), cudf::data_type{cudf::type_id::INT64});
    auto ceil_tens = cudf::binary_operation(
        whole_tens->view(),
        has_remainder_int->view(),
        cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::INT64});
    auto bin_values = cudf::binary_operation(
        ceil_tens->view(),
        cudf::numeric_scalar<std::int64_t>{10},
        cudf::binary_operator::MUL,
        cudf::data_type{cudf::type_id::INT64});
    auto bins = cudf::cast(bin_values->view(), cudf::data_type{cudf::type_id::INT32});

    auto index_a = select_columns(size_both, {"index_A"});
    auto index_b = select_columns(size_both, {"index_B"});
    auto event_a = cudf::gather(events.table->view(), col(index_a, "index_A"));
    auto event_b = cudf::gather(events.table->view(), col(index_b, "index_B"));

    std::vector<std::unique_ptr<cudf::column>> pair_columns;
    pair_columns.push_back(std::make_unique<cudf::column>(event_a->get_column(0)));
    pair_columns.push_back(std::make_unique<cudf::column>(event_b->get_column(0)));
    pair_columns.push_back(std::move(bins));
    return from_columns(std::move(pair_columns), {"event_A", "event_B", "overlap"});
}

Frame sample_nonzero_bins(const Frame& overlaps,
                          std::size_t sample_per_bin,
                          std::uint64_t seed,
                          Clock::time_point start)
{
    std::vector<Frame> selected;
    constexpr std::array<std::int32_t, 3> sampled_bins{10, 20, 30};
    for (const auto bin : sampled_bins) {
        auto subset = pair_filter_by_bin(overlaps, col(overlaps, "overlap"), bin);
        const auto take = std::min<std::size_t>(
            sample_per_bin, static_cast<std::size_t>(subset.table->num_rows()));
        log("Positive overlap bin " + std::to_string(bin) + "%: " +
                std::to_string(subset.table->num_rows()) + " pairs, sampling " +
                std::to_string(take),
            start);
        if (take != 0) {
            subset.table =
                cudf::sample(subset.table->view(),
                             static_cast<cudf::size_type>(take),
                             cudf::sample_with_replacement::FALSE,
                             static_cast<std::int64_t>(seed + bin));
            selected.push_back(std::move(subset));
        }
    }
    for (std::int32_t bin = 40; bin <= 100; bin += 10) {
        auto subset = pair_filter_by_bin(overlaps, col(overlaps, "overlap"), bin);
        log("Positive overlap bin " + std::to_string(bin) + "%: including " +
                std::to_string(subset.table->num_rows()) + " pairs",
            start);
        if (subset.table->num_rows() != 0) {
            selected.push_back(std::move(subset));
        }
    }
    if (selected.empty()) {
        return empty_like(select_columns(overlaps, {"event_A", "event_B", "overlap"}));
    }
    return concat_frames(selected);
}

Frame sample_zero_pairs(const Frame& events,
                        const Frame& positive_pairs,
                        std::size_t requested,
                        std::uint64_t seed,
                        Clock::time_point start)
{
    if (requested == 0) {
        std::vector<std::unique_ptr<cudf::column>> columns;
        columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, 0));
        columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, 0));
        columns.push_back(
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, 0));
        return from_columns(std::move(columns), {"event_A", "event_B", "overlap"});
    }
    const auto event_count = events.table->num_rows();
    const auto max_attempts = requested * 10;
    std::mt19937_64 rng{seed};
    std::uniform_int_distribution<std::int32_t> choose{0, event_count - 1};
    std::vector<std::int32_t> left_indices;
    std::vector<std::int32_t> right_indices;
    left_indices.reserve(max_attempts);
    right_indices.reserve(max_attempts);
    for (std::size_t attempt = 0; attempt < max_attempts; ++attempt) {
        auto left = choose(rng);
        auto right = choose(rng);
        if (left == right) {
            continue;
        }
        if (left > right) {
            std::swap(left, right);
        }
        left_indices.push_back(left);
        right_indices.push_back(right);
    }
    auto left_map = make_index_column(left_indices);
    auto right_map = make_index_column(right_indices);
    auto left_events = cudf::gather(events.table->view(), col(left_map, "index"));
    auto right_events = cudf::gather(events.table->view(), col(right_map, "index"));
    auto candidates = make_pair_table(left_events->get_column(0).view(),
                                      right_events->get_column(0).view());
    candidates.table = cudf::distinct(
        candidates.table->view(), {0, 1}, cudf::duplicate_keep_option::KEEP_FIRST);
    auto normalized_positive_pairs = make_pair_table(
        col(positive_pairs, "event_A"), col(positive_pairs, "event_B"));

    auto [candidate_indices, positive_indices] = [&]() {
        auto indices = cudf::left_join(candidates.table->view(),
                                       normalized_positive_pairs.table->view());
        return std::pair{wrap_index_vector(std::move(*indices.first)),
                         wrap_index_vector(std::move(*indices.second))};
    }();
    auto candidate_rows = gather_frame(candidates, col(candidate_indices, "index"));
    auto absent = cudf::binary_operation(
        col(positive_indices, "index"),
        cudf::numeric_scalar<cudf::size_type>{cudf::JoinNoMatch},
        cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8});
    auto zero_pairs = filter_frame(candidate_rows, absent->view());
    log("Zero-overlap candidates after rejection/deduplication: " +
            std::to_string(zero_pairs.table->num_rows()) + " from " +
            std::to_string(max_attempts) + " random attempts; requested " +
            std::to_string(requested),
        start);
    if (zero_pairs.table->num_rows() > static_cast<cudf::size_type>(requested)) {
        zero_pairs.table = cudf::sample(zero_pairs.table->view(),
                                        static_cast<cudf::size_type>(requested),
                                        cudf::sample_with_replacement::FALSE,
                                        static_cast<std::int64_t>(seed));
    }
    const auto zero_pair_count = zero_pairs.table->num_rows();
    zero_pairs = append_column(
        std::move(zero_pairs),
        cudf::make_column_from_scalar(cudf::numeric_scalar<std::int32_t>{0},
                                      zero_pair_count),
        "overlap");
    return zero_pairs;
}

Frame prepare_pairs(const Frame& input,
                    std::size_t sample_per_bin,
                    std::size_t zero_samples,
                    std::size_t max_combined_events,
                    std::uint64_t seed,
                    Clock::time_point start)
{
    auto events = select_columns(input, {"event_number"});
    events.table =
        cudf::stable_distinct(events.table->view(), {0}, cudf::duplicate_keep_option::KEEP_FIRST);

    auto overlap_pairs = make_overlap_pairs(input, start);
    auto positive_pairs = select_columns(overlap_pairs, {"event_A", "event_B"});
    auto selected = sample_nonzero_bins(overlap_pairs, sample_per_bin, seed, start);
    auto zero_pairs = sample_zero_pairs(events, positive_pairs, zero_samples, seed, start);

    std::vector<Frame> by_bin;
    by_bin.push_back(std::move(zero_pairs));
    for (std::int32_t bin : {10, 20, 30, 40, 50, 60, 70, 80, 90, 100}) {
        auto subset = pair_filter_by_bin(selected, col(selected, "overlap"), bin);
        if (subset.table->num_rows() != 0) {
            by_bin.push_back(std::move(subset));
        }
    }
    if (max_combined_events != 0) {
        const auto total = std::accumulate(
            by_bin.begin(), by_bin.end(), std::uint64_t{0},
            [](std::uint64_t sum, const Frame& frame) {
                return sum + static_cast<std::uint64_t>(frame.table->num_rows());
            });
        if (total > max_combined_events) {
            if (max_combined_events > static_cast<std::size_t>(
                                           std::numeric_limits<cudf::size_type>::max())) {
                throw std::invalid_argument("--max-combined-events is too large for cuDF");
            }
            const auto bin_count = by_bin.size();
            std::vector<std::size_t> takes(bin_count);
            std::vector<long double> remainders(bin_count);
            std::size_t assigned{};
            for (std::size_t i = 0; i < bin_count; ++i) {
                const auto count = static_cast<std::uint64_t>(by_bin[i].table->num_rows());
                const auto exact = static_cast<long double>(count) *
                                   static_cast<long double>(max_combined_events) /
                                   static_cast<long double>(total);
                takes[i] = static_cast<std::size_t>(exact);
                remainders[i] = exact - static_cast<long double>(takes[i]);
                if (takes[i] == 0 && max_combined_events >= bin_count) {
                    takes[i] = 1;
                }
                takes[i] = std::min(takes[i], static_cast<std::size_t>(count));
                assigned += takes[i];
            }
            while (assigned < max_combined_events) {
                auto best = bin_count;
                for (std::size_t i = 0; i < bin_count; ++i) {
                    if (takes[i] < static_cast<std::size_t>(by_bin[i].table->num_rows()) &&
                        (best == bin_count || remainders[i] > remainders[best])) {
                        best = i;
                    }
                }
                if (best == bin_count) {
                    break;
                }
                ++takes[best];
                remainders[best] = 0;
                ++assigned;
            }
            std::vector<Frame> sampled;
            sampled.reserve(bin_count);
            for (std::size_t i = 0; i < bin_count; ++i) {
                if (takes[i] == 0) {
                    continue;
                }
                if (takes[i] < static_cast<std::size_t>(by_bin[i].table->num_rows())) {
                    by_bin[i].table = cudf::sample(
                        by_bin[i].table->view(),
                        static_cast<cudf::size_type>(takes[i]),
                        cudf::sample_with_replacement::FALSE,
                        static_cast<std::int64_t>(seed + i));
                }
                sampled.push_back(std::move(by_bin[i]));
            }
            by_bin = std::move(sampled);
            log("Applied proportional total cap: " + std::to_string(total) + " -> " +
                    std::to_string(assigned) + " combined events",
                start);
        }
    }
    auto pairs = concat_frames(by_bin);
    pairs = assign_event_ids(std::move(pairs), 0);
    log("Selected " + std::to_string(pairs.table->num_rows()) +
            " combined events; 0% bin is listed first, then 10%-100%",
        start);
    return pairs;
}

Frame event_globals(const Frame& input)
{
    auto globals = select_columns(
        input,
        {"event_number", "incoming_momentum", "incoming_momentum_bin", "incoming_theta",
         "incoming_phi"});
    globals.table = cudf::stable_distinct(
        globals.table->view(), {0}, cudf::duplicate_keep_option::KEEP_FIRST);
    return globals;
}

Frame attach_pair_globals(const Frame& pairs, const Frame& globals)
{
    auto pair_a = join_append(pairs,
                              "event_A",
                              globals,
                              "event_number",
                              {"incoming_momentum", "incoming_momentum_bin",
                               "incoming_theta", "incoming_phi"});
    for (auto& name : pair_a.names) {
        if (name == "incoming_momentum" || name == "incoming_momentum_bin" ||
            name == "incoming_theta" || name == "incoming_phi") {
            name += "_A";
        }
    }
    auto pair_ab = join_append(pair_a,
                               "event_B",
                               globals,
                               "event_number",
                               {"incoming_momentum", "incoming_momentum_bin",
                                "incoming_theta", "incoming_phi"});
    for (auto& name : pair_ab.names) {
        if (name == "incoming_momentum" || name == "incoming_momentum_bin" ||
            name == "incoming_theta" || name == "incoming_phi") {
            name += "_B";
        }
    }
    return pair_ab;
}

Frame make_side(const Frame& pairs,
                const Frame& input,
                std::string_view label,
                Clock::time_point start)
{
    auto event_key_name = std::string{"event_"} + std::string{label};
    auto [pair_rows, hit_rows] = inner_join_gather(
        pairs,
        cudf::table_view{std::vector<cudf::column_view>{col(pairs, event_key_name)}},
        input,
        cudf::table_view{std::vector<cudf::column_view>{col(input, "event_number")}});

    std::vector<std::unique_ptr<cudf::column>> columns;
    Names names;
    for (const auto& name : {"new_event_id", "overlap"}) {
        columns.push_back(std::make_unique<cudf::column>(col(pair_rows, name)));
        names.emplace_back(name);
    }
    for (const auto& name : kCoordinateColumns) {
        columns.push_back(std::make_unique<cudf::column>(col(hit_rows, name)));
        names.push_back(name);
    }
    for (const auto& name : {"event_A", "event_B"}) {
        columns.push_back(std::make_unique<cudf::column>(col(pair_rows, name)));
        names.emplace_back(std::string{"source_"} + name);
    }
    const auto energy_name = std::string{"energy_"} + std::string{label};
    columns.push_back(std::make_unique<cudf::column>(col(hit_rows, "energy")));
    names.push_back(energy_name);
    const auto time_name =
        std::string{"earliest_contribution_time_"} + std::string{label};
    columns.push_back(
        std::make_unique<cudf::column>(col(hit_rows, "earliest_contribution_time")));
    names.push_back(time_name);
    for (const auto& name : {"incoming_momentum_A", "incoming_momentum_B",
                             "incoming_momentum_bin_A", "incoming_momentum_bin_B",
                             "incoming_theta_A", "incoming_theta_B", "incoming_phi_A",
                             "incoming_phi_B"}) {
        columns.push_back(std::make_unique<cudf::column>(col(pair_rows, name)));
        names.emplace_back(name);
    }
    log(std::string{"Assembled side "} + std::string{label} + " hit rows: " +
            std::to_string(pair_rows.table->num_rows()),
        start);
    return from_columns(std::move(columns), std::move(names));
}

Frame full_outer_merge(const Frame& side_a, const Frame& side_b, Clock::time_point start)
{
    Names keys{"new_event_id"};
    keys.insert(keys.end(), kCoordinateColumns.begin(), kCoordinateColumns.end());
    auto [left_indices, right_indices] =
        cudf::full_join(view_columns(side_a, keys), view_columns(side_b, keys));
    auto left_map = wrap_index_vector(std::move(*left_indices));
    auto right_map = wrap_index_vector(std::move(*right_indices));
    auto a = gather_frame(side_a, col(left_map, "index"));
    auto b = gather_frame(side_b, col(right_map, "index"));
    auto has_a = cudf::unary_operation(
        cudf::is_null(col(a, "new_event_id"))->view(), cudf::unary_operator::NOT);
    auto has_b = cudf::unary_operation(
        cudf::is_null(col(b, "new_event_id"))->view(), cudf::unary_operator::NOT);
    auto both = cudf::binary_operation(
        has_a->view(), has_b->view(), cudf::binary_operator::LOGICAL_AND,
        cudf::data_type{cudf::type_id::BOOL8});

    auto choose_a = [&](std::string_view name) {
        return cudf::copy_if_else(col(a, name), col(b, name), has_a->view());
    };
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.reserve(kOutputColumns.size());
    columns.push_back(choose_a("new_event_id"));
    columns.push_back(choose_a("overlap"));
    for (const auto& name : kCoordinateColumns) {
        columns.push_back(choose_a(name));
    }

    cudf::numeric_scalar<double> zero{0.0};
    auto energy_a_double =
        cudf::cast(col(a, "energy_A"), cudf::data_type{cudf::type_id::FLOAT64});
    auto energy_b_double =
        cudf::cast(col(b, "energy_B"), cudf::data_type{cudf::type_id::FLOAT64});
    auto energy_a = cudf::replace_nulls(energy_a_double->view(), zero);
    auto energy_b = cudf::replace_nulls(energy_b_double->view(), zero);
    columns.push_back(cudf::binary_operation(
        energy_a->view(), energy_b->view(), cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::FLOAT64}));

    cudf::string_scalar both_origin{"A+B"};
    cudf::string_scalar a_origin{"A"};
    cudf::string_scalar b_origin{"B"};
    auto one_origin =
        cudf::copy_if_else(a_origin, b_origin, has_a->view());
    columns.push_back(cudf::copy_if_else(both_origin, *one_origin, both->view()));
    columns.push_back(choose_a("source_event_A"));
    columns.push_back(choose_a("source_event_B"));
    auto time_a_double = cudf::cast(
        col(a, "earliest_contribution_time_A"), cudf::data_type{cudf::type_id::FLOAT64});
    auto time_b_double = cudf::cast(
        col(b, "earliest_contribution_time_B"), cudf::data_type{cudf::type_id::FLOAT64});
    columns.push_back(cudf::replace_nulls(time_a_double->view(), zero));
    columns.push_back(cudf::replace_nulls(time_b_double->view(), zero));

    for (const auto& name : {"incoming_momentum_A", "incoming_momentum_B",
                             "incoming_momentum_bin_A", "incoming_momentum_bin_B",
                             "incoming_theta_A", "incoming_theta_B", "incoming_phi_A",
                             "incoming_phi_B"}) {
        columns.push_back(choose_a(name));
    }

    auto result = from_columns(std::move(columns), kOutputColumns);
    log("Combined rows after coordinate-key full outer merge: " +
            std::to_string(result.table->num_rows()),
        start);
    return result;
}

Frame build_output(const Frame& input,
                   const Frame& selected_pairs,
                   Clock::time_point start)
{
    auto globals = event_globals(input);
    auto pairs = attach_pair_globals(selected_pairs, globals);
    auto side_a = make_side(pairs, input, "A", start);
    auto side_b = make_side(pairs, input, "B", start);
    return full_outer_merge(side_a, side_b, start);
}

Frame read_input(const std::filesystem::path& path, Clock::time_point start)
{
    auto builder = cudf::io::csv_reader_options::builder(cudf::io::source_info{path.string()});
    builder.use_cols_names(kInputColumns);
    builder.dtypes({
        {"energy", cudf::data_type{cudf::type_id::FLOAT64}},
        {"earliest_contribution_time", cudf::data_type{cudf::type_id::FLOAT64}},
        {"incoming_momentum", cudf::data_type{cudf::type_id::FLOAT64}},
        {"incoming_theta", cudf::data_type{cudf::type_id::FLOAT64}},
        {"incoming_phi", cudf::data_type{cudf::type_id::FLOAT64}},
    });
    auto result = cudf::io::read_csv(builder.build());
    Names names;
    names.reserve(result.metadata.schema_info.size());
    for (const auto& info : result.metadata.schema_info) {
        names.push_back(info.name);
    }
    Frame frame{std::move(result.tbl), std::move(names)};
    if (frame.table->num_rows() == 0) {
        throw std::runtime_error("Input CSV contains no data rows.");
    }
    log("Read " + std::to_string(frame.table->num_rows()) + " hit rows from " + path.string(),
        start);
    log_gpu_memory("After CSV read", start);
    return frame;
}

void write_output(const Frame& output,
                 const std::filesystem::path& path,
                 Clock::time_point start)
{
    auto temporary_path = path;
    temporary_path += ".tmp." +
                      std::to_string(Clock::now().time_since_epoch().count());
    try {
        auto options = cudf::io::csv_writer_options::builder(
                           cudf::io::sink_info{temporary_path.string()}, output.table->view())
                           .names(kOutputColumns)
                           .include_header(true)
                           .build();
        cudf::io::write_csv(options);
        std::filesystem::rename(temporary_path, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary_path, ignored);
        throw;
    }
    log("Wrote " + std::to_string(output.table->num_rows()) + " rows x " +
            std::to_string(output.table->num_columns()) + " columns to " + path.string(),
        start);
}

}  // namespace

int run(const Options& options)
{
    const auto start = Clock::now();
    try {
        if (!std::filesystem::is_regular_file(options.input)) {
            throw std::runtime_error("Input CSV does not exist: " + options.input.string());
        }
        if (std::filesystem::absolute(options.input) ==
            std::filesystem::absolute(options.output)) {
            throw std::runtime_error("Input and output paths must be different.");
        }
        if (options.sample_per_bin > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()) ||
            options.zero_samples > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
            throw std::runtime_error("Sampling counts exceed cuDF's maximum table row count.");
        }
        if (options.seed >
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::runtime_error("Seed exceeds cuDF's maximum signed 64-bit seed.");
        }
        log("Input: " + options.input.string(), start);
        log("Output: " + options.output.string(), start);
        log("Seed: " + std::to_string(options.seed) + "; sample/bin: " +
                std::to_string(options.sample_per_bin) + "; zero samples: " +
                std::to_string(options.zero_samples),
            start);

        auto input = read_input(options.input, start);
        auto pairs = prepare_pairs(
            input, options.sample_per_bin, options.zero_samples, options.max_combined_events,
            options.seed, start);
        auto output = build_output(input, pairs, start);
        write_output(output, options.output, start);
        log_gpu_memory("At completion", start);
        log("Completed successfully", start);
        return 0;
    } catch (...) {
        log_gpu_memory("At failure", start);
        throw;
    }
}

}
