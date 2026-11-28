#include "plan.hpp"

#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <limits>

namespace duckdb {
namespace splicade {

SplicadeType Type(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::BOOLEAN: return SPLICADE_BOOL;
	case LogicalTypeId::TINYINT: return SPLICADE_I8;
	case LogicalTypeId::SMALLINT: return SPLICADE_I16;
	case LogicalTypeId::INTEGER: return SPLICADE_I32;
	case LogicalTypeId::BIGINT: return SPLICADE_I64;
	case LogicalTypeId::HUGEINT: return SPLICADE_I128;
	case LogicalTypeId::UTINYINT: return SPLICADE_U8;
	case LogicalTypeId::USMALLINT: return SPLICADE_U16;
	case LogicalTypeId::UINTEGER: return SPLICADE_U32;
	default: throw Unsupported("type " + type.ToString());
	}
}

static string TypeName(const LogicalType &type) {
	switch (Type(type)) {
	case SPLICADE_BOOL: return "bool";
	case SPLICADE_I8: return "i8";
	case SPLICADE_I16: return "i16";
	case SPLICADE_I32: return "i32";
	case SPLICADE_I64: return "i64";
	case SPLICADE_I128: return "i128";
	case SPLICADE_U8: return "u8";
	case SPLICADE_U16: return "u16";
	case SPLICADE_U32: return "u32";
	}
	throw InternalException("Unknown Splicade type");
}

// All strings inserted in the plan are fixed operator/type names. User values
// are encoded as numbers or null after validating their DuckDB types.
static string Array(const vector<string> &items) {
	string result = "[";
	for (idx_t i = 0; i < items.size(); ++i) {
		if (i) {
			result += ",";
		}
		result += items[i];
	}
	return result + "]";
}

static string Schema(const vector<LogicalType> &types) {
	vector<string> schema;
	for (auto &type : types) {
		schema.push_back("\"" + TypeName(type) + "\"");
	}
	return Array(schema);
}

static string Column(idx_t column) {
	return "{\"op\":\"column\",\"index\":" + std::to_string(column) + "}";
}

static idx_t ColumnIndex(const Expression &expr, const vector<ColumnBinding> &bindings) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		throw Unsupported("expected a bound column in " + expr.GetName());
	}
	const auto &ref = expr.Cast<BoundColumnRefExpression>();
	for (idx_t i = 0; i < bindings.size(); ++i) {
		if (!ref.depth && ref.binding == bindings[i]) {
			return i;
		}
	}
	throw Unsupported("unresolved column " + expr.GetName());
}

static string Comparison(ExpressionType type) {
	switch (type) {
	case ExpressionType::COMPARE_EQUAL: return "eq";
	case ExpressionType::COMPARE_NOTEQUAL: return "ne";
	case ExpressionType::COMPARE_LESSTHAN: return "lt";
	case ExpressionType::COMPARE_LESSTHANOREQUALTO: return "le";
	case ExpressionType::COMPARE_GREATERTHAN: return "gt";
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return "ge";
	default: throw Unsupported("comparison " + ExpressionTypeToString(type));
	}
}

static string Binary(const string &kind, const string &left, const string &right) {
	return "{\"op\":\"binary\",\"kind\":\"" + kind + "\",\"left\":" + left + ",\"right\":" + right + "}";
}

static bool NarrowInteger(SplicadeType type) {
	return (type >= SPLICADE_I8 && type <= SPLICADE_I64) ||
	       (type >= SPLICADE_U8 && type <= SPLICADE_U32);
}

static string Cast(const string &type, const string &input) {
	return "{\"op\":\"cast\",\"ty\":\"" + type + "\",\"input\":" + input + "}";
}

static string Number(const Value &value) {
	return value.IsNull() ? "null" : std::to_string(value.GetValue<int64_t>());
}

static string Scalar(const Expression &expr, const vector<ColumnBinding> &bindings, bool predicate = false) {
	const auto ty = Type(expr.return_type);
	switch (expr.GetExpressionClass()) {
	case ExpressionClass::BOUND_COLUMN_REF:
		return Column(ColumnIndex(expr, bindings));
	case ExpressionClass::BOUND_CONSTANT: {
		auto &value = expr.Cast<BoundConstantExpression>().value;
		if (ty == SPLICADE_I128) {
			throw Unsupported("128-bit literal");
		}
		return "{\"op\":\"literal\",\"ty\":\"" + TypeName(expr.return_type) + "\",\"value\":" +
		       Number(value) + "}";
	}
	case ExpressionClass::BOUND_COMPARISON: {
		auto &cmp = expr.Cast<BoundComparisonExpression>();
		if (cmp.left->return_type != cmp.right->return_type || Type(cmp.left->return_type) == SPLICADE_I128) {
			throw Unsupported("comparison operands " + expr.GetName());
		}
		return Binary(Comparison(expr.GetExpressionType()), Scalar(*cmp.left, bindings, predicate),
		              Scalar(*cmp.right, bindings, predicate));
	}
	case ExpressionClass::BOUND_FUNCTION: {
		auto &call = expr.Cast<BoundFunctionExpression>();
		auto &name = call.function.name;
		auto compress = name.find("__internal_compress_integral_") == 0;
		auto decompress = name.find("__internal_decompress_integral_") == 0;
		if ((compress || decompress) && NarrowInteger(ty) && call.children.size() == 2 &&
		    NarrowInteger(Type(call.children[0]->return_type)) &&
		    NarrowInteger(Type(call.children[1]->return_type)) &&
		    call.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
			auto data = Cast("i64", Scalar(*call.children[0], bindings, predicate));
			auto offset = Cast("i64", Scalar(*call.children[1], bindings, predicate));
			return Cast(TypeName(expr.return_type), Binary(compress ? "sub" : "add", data, offset));
		}
		if (call.is_operator && call.children.size() == 2 && NarrowInteger(ty) &&
		    call.children[0]->return_type == expr.return_type && call.children[1]->return_type == expr.return_type &&
		    (name == "+" || name == "-" || name == "*")) {
			return Binary(name == "+" ? "add" : name == "-" ? "sub" : "mul",
			              Scalar(*call.children[0], bindings, predicate), Scalar(*call.children[1], bindings, predicate));
		}
		break;
	}
	case ExpressionClass::BOUND_CAST: {
		auto &cast = expr.Cast<BoundCastExpression>();
		if (!cast.try_cast && NarrowInteger(ty) && NarrowInteger(Type(cast.child->return_type))) {
			return Cast(TypeName(expr.return_type), Scalar(*cast.child, bindings, predicate));
		}
		break;
	}
	case ExpressionClass::BOUND_CONJUNCTION: {
		auto &conjunction = expr.Cast<BoundConjunctionExpression>();
		// DuckDB's WHERE conjunction selects lanes progressively. An eager
		// nested conjunction is equivalent only when its branches cannot throw.
		if (predicate && expr.CanThrow()) {
			throw Unsupported("fallible conjunction in a filter");
		}
		if (conjunction.children.empty()) {
			break;
		}
		auto value = Scalar(*conjunction.children.front(), bindings, predicate);
		auto kind = expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND ? "and" : "or";
		for (idx_t i = 1; i < conjunction.children.size(); ++i) {
			value = Binary(kind, value, Scalar(*conjunction.children[i], bindings, predicate));
		}
		return value;
	}
	case ExpressionClass::BOUND_OPERATOR: {
		auto &op = expr.Cast<BoundOperatorExpression>();
		if (op.children.size() != 1 || Type(op.children[0]->return_type) == SPLICADE_I128) {
			break;
		}
		auto input = Scalar(*op.children[0], bindings, predicate);
		switch (expr.GetExpressionType()) {
		case ExpressionType::OPERATOR_IS_NULL:
			return "{\"op\":\"is_null\",\"input\":" + input + ",\"invert\":false}";
		case ExpressionType::OPERATOR_IS_NOT_NULL:
			return "{\"op\":\"is_null\",\"input\":" + input + ",\"invert\":true}";
		case ExpressionType::OPERATOR_NOT:
			return "{\"op\":\"not\",\"input\":" + input + "}";
		default:
			break;
		}
		break;
	}
	default:
		break;
	}
	throw Unsupported("expression " + expr.GetName());
}

static string Unary(const string &op, const string &input, const string &fields = "") {
	return "{\"op\":\"" + op + "\",\"input\":" + input + fields + "}";
}

static string Project(const string &input, const vector<string> &expressions) {
	return Unary("project", input, ",\"expressions\":" + Array(expressions));
}

static string ProjectMap(string input, const vector<idx_t> &map) {
	if (map.empty()) {
		return input;
	}
	vector<string> columns;
	for (auto index : map) {
		columns.push_back(Column(index));
	}
	return Project(input, columns);
}

// Materializing operators consume column indices. Evaluate computed keys
// and aggregate arguments in the same fused projection as upstream stages.
struct ExpressionColumns {
	explicit ExpressionColumns(const vector<ColumnBinding> &bindings) : bindings(bindings) {
		for (idx_t i = 0; i < bindings.size(); ++i) {
			expressions.push_back(Column(i));
		}
	}

	idx_t Add(const Expression &expr) {
		if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
			return ColumnIndex(expr, bindings);
		}
		auto index = expressions.size();
		expressions.push_back(Scalar(expr, bindings));
		return index;
	}

	string Input(const string &input) const {
		return expressions.size() == bindings.size() ? input : Project(input, expressions);
	}

	const vector<ColumnBinding> &bindings;
	vector<string> expressions;
};

static string Limit(const string &input, idx_t count, idx_t offset) {
	return Unary("limit", input, ",\"count\":" + std::to_string(count) + ",\"offset\":" + std::to_string(offset));
}

static idx_t LimitValue(const BoundLimitNode &limit, idx_t fallback) {
	switch (limit.Type()) {
	case LimitNodeType::UNSET: return fallback;
	case LimitNodeType::CONSTANT_VALUE: return limit.GetConstantValue();
	default: throw Unsupported("non-constant or percentage limit");
	}
}

static string Sort(const string &input, const vector<BoundOrderByNode> &orders,
                   const vector<ColumnBinding> &bindings) {
	vector<string> keys;
	for (auto &order : orders) {
		if ((order.type != OrderType::ASCENDING && order.type != OrderType::DESCENDING) ||
		    (order.null_order != OrderByNullType::NULLS_FIRST && order.null_order != OrderByNullType::NULLS_LAST)) {
			throw Unsupported("unresolved sort direction");
		}
		keys.push_back("{\"column\":" + std::to_string(ColumnIndex(*order.expression, bindings)) +
		               ",\"descending\":" + (order.type == OrderType::DESCENDING ? "true" : "false") +
		               ",\"nulls_first\":" + (order.null_order == OrderByNullType::NULLS_FIRST ? "true" : "false") + "}");
	}
	return Unary("sort", input, ",\"keys\":" + Array(keys));
}

static string Aggregate(const string &input, const LogicalAggregate &op, const vector<ColumnBinding> &bindings) {
	if (op.grouping_sets.size() > 1 || !op.grouping_functions.empty() ||
	    (op.grouping_sets.size() == 1 && op.grouping_sets[0].size() != op.groups.size())) {
		throw Unsupported("grouping sets");
	}
	ExpressionColumns columns(bindings);
	vector<string> groups;
	for (auto &group : op.groups) {
		groups.push_back(std::to_string(columns.Add(*group)));
	}
	vector<string> aggregates;
	for (auto &expr : op.expressions) {
		auto &aggregate = expr->Cast<BoundAggregateExpression>();
		auto name = aggregate.function.name;
		if (aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys || aggregate.children.size() > 1) {
			throw Unsupported("aggregate " + expr->GetName());
		}
		if (name == "count_star") {
			name = "count";
		} else if (name == "sum_no_overflow") {
			name = "sum";
		}
		if (name != "count" && name != "sum" && name != "min" && name != "max") {
			throw Unsupported("aggregate " + name);
		}
		if (name == "sum" && (aggregate.children.size() != 1 || Type(aggregate.children[0]->return_type) == SPLICADE_BOOL ||
		                      Type(expr->return_type) != SPLICADE_I128)) {
			throw Unsupported("SUM signature");
		}
		auto column = aggregate.children.empty() ? "null" : std::to_string(columns.Add(*aggregate.children[0]));
		aggregates.push_back("{\"op\":\"" + name + "\",\"column\":" + column + "}");
	}
	return Unary("aggregate", columns.Input(input), ",\"groups\":" + Array(groups) + ",\"aggregates\":" + Array(aggregates));
}

static string Pair(const string &op, const string &left, const string &right, const string &fields = "") {
	return "{\"op\":\"" + op + "\",\"left\":" + left + ",\"right\":" + right + fields + "}";
}

string Translation::Lower(LogicalOperator &op) {
	for (auto &type : op.types) {
		Type(type);
	}
	using T = LogicalOperatorType;
	switch (op.type) {
	case T::LOGICAL_GET: {
		auto &scan = op.Cast<LogicalGet>();
		auto &name = scan.function.name;
		const bool table = name == "seq_scan" && scan.function.function && scan.function.projection_pushdown;
		const bool range = (name == "range" || name == "generate_series") && scan.function.in_out_function &&
		                   scan.returned_types.size() == 1 && scan.GetColumnIds().size() == 1 &&
		                   scan.GetColumnIds()[0].GetPrimaryIndex() == 0;
		if ((!table && !range) || !op.children.empty() || scan.function.supports_pushdown_type) {
			throw Unsupported("scan " + name);
		}
		const auto source = scans.size();
		scans.push_back(&op);
		return "{\"op\":\"scan\",\"source\":" + std::to_string(source) + ",\"schema\":" + Schema(op.types) + "}";
	}
	case T::LOGICAL_DUMMY_SCAN:
		return "{\"op\":\"unit\"}";
	case T::LOGICAL_EMPTY_RESULT:
		return "{\"op\":\"empty\",\"schema\":" + Schema(op.types) + "}";
	case T::LOGICAL_EXPRESSION_GET: {
		if (op.children.size() != 1 || op.children[0]->type != T::LOGICAL_DUMMY_SCAN) {
			throw Unsupported("VALUES with a dependent input");
		}
		vector<string> rows;
		for (auto &row : op.Cast<LogicalExpressionGet>().expressions) {
			vector<string> expressions;
			for (auto &expr : row) {
				if (expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
				    Type(expr->return_type) == SPLICADE_I128) {
					throw Unsupported("non-constant or 128-bit VALUES");
				}
				expressions.push_back(Number(expr->Cast<BoundConstantExpression>().value));
			}
			rows.push_back(Array(expressions));
		}
		return "{\"op\":\"values\",\"schema\":" + Schema(op.types) + ",\"rows\":" + Array(rows) + "}";
	}
	case T::LOGICAL_COMPARISON_JOIN: {
		auto &join = op.Cast<LogicalComparisonJoin>();
		if (join.join_type != JoinType::INNER || join.predicate || join.conditions.empty()) {
			throw Unsupported("join kind " + JoinTypeToString(join.join_type));
		}
		auto left = Lower(*op.children[0]);
		auto right = Lower(*op.children[1]);
		auto left_bindings = op.children[0]->GetColumnBindings();
		auto right_bindings = op.children[1]->GetColumnBindings();
		vector<string> keys;
		for (auto &condition : join.conditions) {
			if (condition.comparison != ExpressionType::COMPARE_EQUAL ||
			    condition.left->return_type != condition.right->return_type) {
				throw Unsupported("non-equality join key");
			}
			keys.push_back("[" + std::to_string(ColumnIndex(*condition.left, left_bindings)) + "," +
			               std::to_string(ColumnIndex(*condition.right, right_bindings)) + "]");
		}
		auto result = Pair("inner_join", left, right, ",\"keys\":" + Array(keys));
		if (!join.left_projection_map.empty() || !join.right_projection_map.empty()) {
			vector<idx_t> map;
			for (idx_t i = 0; i < left_bindings.size(); ++i) {
				if (join.left_projection_map.empty()) {
					map.push_back(i);
				}
			}
			for (auto index : join.left_projection_map) {
				map.push_back(index);
			}
			for (idx_t i = 0; i < right_bindings.size(); ++i) {
				if (join.right_projection_map.empty()) {
					map.push_back(left_bindings.size() + i);
				}
			}
			for (auto index : join.right_projection_map) {
				map.push_back(left_bindings.size() + index);
			}
			return ProjectMap(result, map);
		}
		return result;
	}
	case T::LOGICAL_UNION: {
		if (op.children.size() != 2) {
			throw Unsupported("multiway UNION");
		}
		auto left = Lower(*op.children[0]);
		auto right = Lower(*op.children[1]);
		auto result = Pair("union_all", left, right);
		return op.Cast<LogicalSetOperation>().setop_all ? result : Unary("distinct", result);
	}
	default:
		break;
	}

	if (op.children.size() != 1) {
		throw Unsupported("operator " + op.GetName());
	}
	const auto bindings = op.children[0]->GetColumnBindings();
	auto input = Lower(*op.children[0]);
	switch (op.type) {
	case T::LOGICAL_PROJECTION: {
		vector<string> columns;
		for (auto &expr : op.expressions) {
			columns.push_back(Scalar(*expr, bindings));
		}
		return Project(input, columns);
	}
	case T::LOGICAL_FILTER:
		for (auto &expr : op.expressions) {
			input = Unary("filter", input, ",\"predicate\":" + Scalar(*expr, bindings, true));
		}
		return ProjectMap(input, op.Cast<LogicalFilter>().projection_map);
	case T::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return Aggregate(input, op.Cast<LogicalAggregate>(), bindings);
	case T::LOGICAL_ORDER_BY: {
		auto &sort = op.Cast<LogicalOrder>();
		return ProjectMap(Sort(input, sort.orders, bindings), sort.projection_map);
	}
	case T::LOGICAL_TOP_N: {
		auto &top = op.Cast<LogicalTopN>();
		return Limit(Sort(input, top.orders, bindings), top.limit, top.offset);
	}
	case T::LOGICAL_LIMIT: {
		auto &limit = op.Cast<LogicalLimit>();
		return Limit(input, LimitValue(limit.limit_val, std::numeric_limits<idx_t>::max()),
		             LimitValue(limit.offset_val, 0));
	}
	case T::LOGICAL_DISTINCT: {
		auto &distinct = op.Cast<LogicalDistinct>();
		if (distinct.distinct_type != DistinctType::DISTINCT || distinct.order_by) {
			throw Unsupported("DISTINCT ON or ordered distinct");
		}
		vector<bool> seen(bindings.size(), false);
		for (auto &target : distinct.distinct_targets) {
			seen[ColumnIndex(*target, bindings)] = true;
		}
		for (bool present : seen) {
			if (!present && !distinct.distinct_targets.empty()) {
				throw Unsupported("partial distinct");
			}
		}
		return Unary("distinct", input);
	}
	default:
		throw Unsupported("operator " + op.GetName());
	}
}

} // namespace splicade
} // namespace duckdb
