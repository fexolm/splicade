#include "plan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"

#include <algorithm>
#include <memory>

namespace duckdb {
namespace splicade {

using Query = std::shared_ptr<SplicadeQuery>;
using Inputs = std::unique_ptr<SplicadeInputs, decltype(&splicade_inputs_free)>;
using Result = std::unique_ptr<SplicadeResult, decltype(&splicade_result_free)>;

struct AbiError {
	char *value = nullptr;

	~AbiError() {
		splicade_error_free(value);
	}

	string Message() const {
		return value ? string(value) : "unknown error";
	}

	[[noreturn]] void Raise() const {
		auto message = Message();
		if (message == "integer overflow") {
			throw OutOfRangeException("Splicade integer overflow");
		}
		throw InternalException("Splicade: %s", message);
	}
};

static SplicadeInt Read(const Value &value) {
	if (value.type().id() == LogicalTypeId::HUGEINT) {
		auto integer = value.GetValue<hugeint_t>();
		return {integer.lower, integer.upper};
	}
	auto integer = value.GetValue<int64_t>();
	return {static_cast<uint64_t>(integer), integer < 0 ? -1 : 0};
}

static Value Write(const LogicalType &type, SplicadeInt value) {
	const auto integer = static_cast<int64_t>(value.low);
	switch (Type(type)) {
	case SPLICADE_BOOL: return Value::BOOLEAN(integer != 0);
	case SPLICADE_I8: return Value::TINYINT(static_cast<int8_t>(integer));
	case SPLICADE_I16: return Value::SMALLINT(static_cast<int16_t>(integer));
	case SPLICADE_I32: return Value::INTEGER(static_cast<int32_t>(integer));
	case SPLICADE_I64: return Value::BIGINT(integer);
	case SPLICADE_I128: return Value::HUGEINT(hugeint_t(value.high, value.low));
	case SPLICADE_U8: return Value::UTINYINT(static_cast<uint8_t>(integer));
	case SPLICADE_U16: return Value::USMALLINT(static_cast<uint16_t>(integer));
	case SPLICADE_U32: return Value::UINTEGER(static_cast<uint32_t>(integer));
	}
	throw InternalException("Unknown Splicade result type");
}

static void Append(SplicadeInputs &inputs, idx_t source, DataChunk &chunk) {
	vector<vector<SplicadeInt>> values(chunk.ColumnCount());
	vector<vector<uint8_t>> validity(chunk.ColumnCount());
	vector<SplicadeColumnView> views;
	for (idx_t col = 0; col < chunk.ColumnCount(); ++col) {
		values[col].resize(chunk.size());
		validity[col].resize(chunk.size());
		for (idx_t row = 0; row < chunk.size(); ++row) {
			auto value = chunk.GetValue(col, row);
			if (!value.IsNull()) {
				values[col][row] = Read(value);
				validity[col][row] = 1;
			}
		}
		views.push_back({values[col].data(), validity[col].data()});
	}
	AbiError error;
	if (!splicade_inputs_append(&inputs, source, views.data(), views.size(), chunk.size(), &error.value)) {
		error.Raise();
	}
}

struct SourceState : GlobalSourceState {
	Result result {nullptr, splicade_result_free};
	idx_t offset = 0;
};

class PhysicalSplicade : public PhysicalOperator {
public:
	PhysicalSplicade(PhysicalPlan &plan, vector<LogicalType> types, idx_t estimate, Query query,
	                 vector<const PhysicalOperator *> scans)
	    : PhysicalOperator(plan, PhysicalOperatorType::EXTENSION, std::move(types), estimate),
	      query(std::move(query)), scans(std::move(scans)) {
	}

	string GetName() const override {
		return "SPLICADE (" + std::to_string(splicade_query_fused_kernels(query.get())) + " kernels)";
	}

	bool IsSource() const override {
		return true;
	}

	unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &) const override {
		return make_uniq<SourceState>();
	}

	SourceResultType GetData(ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input) const override {
		auto &state = static_cast<SourceState &>(input.global_state);
		CheckInterrupt(context);
		if (!state.result) {
			state.result = Execute(context, input);
		}
		const auto total = splicade_result_rows(state.result.get());
		if (state.offset == total) {
			return SourceResultType::FINISHED;
		}
		const auto count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, total - state.offset);
		vector<SplicadeInt> values(count);
		vector<uint8_t> valid(count);
		chunk.SetCardinality(count);
		for (idx_t col = 0; col < types.size(); ++col) {
			AbiError error;
			if (!splicade_result_read(state.result.get(), col, state.offset, count, values.data(), valid.data(),
			                          &error.value)) {
				error.Raise();
			}
			for (idx_t row = 0; row < count; ++row) {
				chunk.SetValue(col, row, valid[row] ? Write(types[col], values[row]) : Value(types[col]));
			}
		}
		state.offset += count;
		return SourceResultType::HAVE_MORE_OUTPUT;
	}

private:
	Query query;
	// The query's PhysicalPlan arena owns these scans for the full lifetime
	// of this operator. They are driven here inside the current transaction.
	vector<const PhysicalOperator *> scans;

	static void CheckInterrupt(ExecutionContext &context) {
		if (context.client.interrupted) {
			throw InterruptException();
		}
	}

	Result Execute(ExecutionContext &context, OperatorSourceInput &input) const {
		AbiError error;
		Inputs inputs(splicade_inputs_new(query.get(), &error.value), splicade_inputs_free);
		if (!inputs) {
			error.Raise();
		}
		for (idx_t source = 0; source < scans.size(); ++source) {
			auto &scan = *scans[source];
			auto global = scan.GetGlobalSourceState(context.client);
			auto local = scan.GetLocalSourceState(context, *global);
			OperatorSourceInput scanner {*global, *local, input.interrupt_state};
			DataChunk batch;
			batch.Initialize(Allocator::Get(context.client), scan.GetTypes());
			while (true) {
				CheckInterrupt(context);
				batch.Reset();
				auto status = scan.GetData(context, batch, scanner);
				if (status == SourceResultType::BLOCKED) {
					throw NotImplementedException("Splicade: asynchronous scans are not supported");
				}
				if (batch.size()) {
					Append(*inputs, source, batch);
				}
				if (status == SourceResultType::FINISHED) {
					break;
				}
			}
		}
		Result result(splicade_query_execute(query.get(), inputs.get(), &error.value), splicade_result_free);
		if (!result) {
			error.Raise();
		}
		return result;
	}
};

class LogicalSplicade : public LogicalExtensionOperator {
public:
	LogicalSplicade(Query query, vector<ColumnBinding> bindings, vector<LogicalType> types, idx_t estimate)
	    : query(std::move(query)), bindings(std::move(bindings)), result_types(std::move(types)) {
		SetEstimatedCardinality(estimate);
	}

	vector<ColumnBinding> GetColumnBindings() override {
		return bindings;
	}

	string GetName() const override {
		return "SPLICADE";
	}

	string GetExtensionName() const override {
		return "splicade";
	}

	bool SupportSerialization() const override {
		return false;
	}

	PhysicalOperator &CreatePlan(ClientContext &, PhysicalPlanGenerator &planner) override {
		vector<const PhysicalOperator *> scans;
		for (auto &child : children) {
			auto &scan = planner.CreatePlan(*child);
			if (scan.type != PhysicalOperatorType::TABLE_SCAN) {
				throw InternalException("Splicade expected a physical table scan");
			}
			scans.push_back(&scan);
		}
		return planner.Make<PhysicalSplicade>(types, estimated_cardinality, query, std::move(scans));
	}

protected:
	void ResolveTypes() override {
		types = result_types;
	}

private:
	Query query;
	vector<ColumnBinding> bindings;
	vector<LogicalType> result_types;
};

static void MoveScans(unique_ptr<LogicalOperator> &node, const vector<LogicalOperator *> &sources,
                      vector<unique_ptr<LogicalOperator>> &scans) {
	auto source = std::find(sources.begin(), sources.end(), node.get());
	if (source != sources.end()) {
		scans[source - sources.begin()] = std::move(node);
		return;
	}
	for (auto &child : node->children) {
		MoveScans(child, sources, scans);
	}
}

static bool SelectRoot(LogicalOperatorType type) {
	using T = LogicalOperatorType;
	switch (type) {
	case T::LOGICAL_COPY_TO_FILE:
	case T::LOGICAL_COPY_DATABASE:
	case T::LOGICAL_EXTENSION_OPERATOR:
	case T::LOGICAL_INVALID:
		return false;
	default:
		return static_cast<uint8_t>(type) < static_cast<uint8_t>(T::LOGICAL_INSERT);
	}
}

static void Optimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &root) {
	Value setting;
	input.context.TryGetCurrentSetting("splicade_mode", setting);
	auto mode = setting.IsNull() ? "auto" : setting.GetValue<string>();
	if (mode == "off") {
		return;
	}
	if (mode != "auto" && mode != "strict") {
		throw InvalidInputException("splicade_mode must be off, auto, or strict");
	}

	auto &op = root->type == LogicalOperatorType::LOGICAL_EXPLAIN ? root->children[0] : root;
	if (!SelectRoot(op->type)) {
		return;
	}
	op->ResolveOperatorTypes();
	Translation translation;
	string plan;
	try {
		plan = translation.Lower(*op);
	} catch (const Unsupported &error) {
		if (mode == "strict") {
			throw NotImplementedException("Splicade: %s is not supported", error.reason);
		}
		return;
	}
	AbiError error;
	Query query(splicade_query_compile(reinterpret_cast<const uint8_t *>(plan.data()), plan.size(), &error.value),
	            splicade_query_free);
	if (!query) {
		error.Raise();
	}
	if (splicade_query_columns(query.get()) != op->types.size()) {
		throw InternalException("Splicade plan output width differs from DuckDB plan");
	}
	for (idx_t col = 0; col < op->types.size(); ++col) {
		if (splicade_query_column_type(query.get(), col) != Type(op->types[col])) {
			throw InternalException("Splicade plan output type differs from DuckDB plan");
		}
	}
	auto wrapper = make_uniq<LogicalSplicade>(std::move(query), op->GetColumnBindings(), op->types,
	                                        op->estimated_cardinality);
	wrapper->children.resize(translation.scans.size());
	MoveScans(op, translation.scans, wrapper->children);
	op = std::move(wrapper);
}

void Load(ExtensionLoader &loader) {
	auto &config = DBConfig::GetConfig(loader.GetDatabaseInstance());
	config.AddExtensionOption("splicade_mode", "Selects Splicade execution (off, auto, or strict)",
	                          LogicalType::VARCHAR, Value("auto"));
	OptimizerExtension optimizer;
	optimizer.optimize_function = Optimize;
	config.optimizer_extensions.push_back(std::move(optimizer));
}

} // namespace splicade
} // namespace duckdb

extern "C" {
DUCKDB_CPP_EXTENSION_ENTRY(splicade, loader) {
	duckdb::splicade::Load(loader);
}
}
