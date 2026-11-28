#pragma once

#include "duckdb/planner/logical_operator.hpp"
#include "splicade.h"

namespace duckdb {
namespace splicade {

struct Unsupported {
	explicit Unsupported(string reason) : reason(std::move(reason)) {
	}
	string reason;
};

struct Translation {
	string Lower(LogicalOperator &op);
	vector<LogicalOperator *> scans;
};

SplicadeType Type(const LogicalType &type);

} // namespace splicade
} // namespace duckdb
