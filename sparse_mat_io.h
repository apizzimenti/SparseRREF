
#ifndef SPARSE_MAT_IO
#define SPARSE_MAT_IO

#include "scalar.h"

namespace SparseRREF {
	// IO
	template <typename T, typename index_t, typename S>
	sparse_mat<T, index_t> sparse_mat_read(S& st, const field_t& F) {
		if (!st.is_open()) {
			std::cerr << "Error: sparse_mat_read: file not open." << std::endl;
			return sparse_mat<T, index_t>();
		}

		std::string line;
		std::vector<size_t> dims;
		sparse_mat<T, index_t> mat;
		size_t declared_nnz = 0, entries_read = 0;
		bool has_declared_nnz = false;

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			size_t start = 0;
			size_t end = line.find(' ');
			while (end != std::string::npos) {
				if (start != end) {
					uint64_t dim = 0;
					if (!string_to_ull(line.substr(start, end - start), dim)) {
						std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
						return sparse_mat<T, index_t>();
					}
					dims.push_back(dim);
				}
				start = end + 1;
				end = line.find(' ', start);
			}
			if (start < line.size()) {
				// the third number of a coordinate header is the entry count; an SMS header carries a
				// type letter there instead, and that one is not a number and is not checked
				uint64_t declared = 0;
				has_declared_nnz = string_to_ull(line.substr(start), declared);
				declared_nnz = static_cast<size_t>(declared);
				if (dims.size() != 2) {
					std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
					return sparse_mat<T, index_t>();
				}
				mat = sparse_mat<T, index_t>(dims[0], dims[1]);
			}
			break;
		}

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			bool is_end = false;
			size_t rowcol[2];
			size_t* rowcolptr = rowcol;
			size_t start = 0;
			size_t end = line.find(' ');
			size_t count = 0;

			while (end != std::string::npos && count < 2) {
				if (start != end) {
					uint64_t val = 0;
					if (!string_to_ull(line.substr(start, end - start), val)) {
						std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
						return sparse_mat<T, index_t>();
					}
					if (val == 0) {
						is_end = true;
						break;
					}
					*rowcolptr = val - 1;
					rowcolptr++;
					count++;
				}
				start = end + 1;
				end = line.find(' ', start);
			}

			if (is_end)
				break;

			if (count != 2) {
				std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
				return sparse_mat<T, index_t>();
			}

			// set_str returns a non-zero value for a literal that is not a number in this field,
			// which must be reported instead of being stored as an unvalidated value; the value
			// is normalized, since the arithmetic below assumes the canonical form
			T val{};
			int val_ok = 0;
			if constexpr (std::is_same_v<T, ulong>) {
				rat_t raw_val;
				val_ok = raw_val.set_str(line.substr(start), 10, true);
				val = raw_val % F.mod;
			}
			else if constexpr (std::is_same_v<T, rat_t>) {
				val_ok = val.set_str(line.substr(start), 10, true);
			}
			else if constexpr (std::is_same_v<T, int_t>) {
				val_ok = val.set_str(line.substr(start));
			}

			if (val_ok != 0) {
				std::cerr << "Error: sparse_mat_read: the value is not a number: "
					<< line.substr(start) << std::endl;
				return sparse_mat<T, index_t>();
			}

			// the indices come from the file: a malformed one must not index the rows of the matrix
			if (rowcol[0] >= mat.nrow || rowcol[1] >= mat.ncol) {
				report_error("sparse_mat_read: an index is out of range");
				return sparse_mat<T, index_t>();
			}

			entries_read++;
			mat[rowcol[0]].push_back(rowcol[1], val);
		}

		if (has_declared_nnz && entries_read != declared_nnz) {
			report_error("sparse_mat_read: the number of entries does not match the header");
			return sparse_mat<T, index_t>();
		}

		// a position listed more than once means one entry holding the sum of its values
		for (size_t i = 0; i < mat.nrow; i++)
			mat[i].merge_duplicates(F);

		return mat;
	}

	template <typename T, typename S, typename index_t>
	void sparse_mat_write(sparse_mat<T, index_t>& mat, S& st, enum SPARSE_FILE_TYPE type) {
		switch (type) {
		case SPARSE_FILE_TYPE_PLAIN:
			st << mat.nrow << ' ' << mat.ncol << ' ' << mat.nnz() << '\n';
			break;
		case SPARSE_FILE_TYPE_MTX: {
			// MatrixMarket has no field for rationals: such a matrix keeps the p/q values the library
			// reads back, and its header announces them as a "rational" field instead of claiming
			// integers; an integral matrix keeps the standard header
			if constexpr (std::is_same_v<T, rat_t>) {
				bool integral = true;
				for (size_t i = 0; i < mat.nrow && integral; i++)
					for (size_t j = 0; j < mat[i].nnz() && integral; j++)
						integral = mat[i].entries[j].is_integer();
				st << (integral ? "%%MatrixMarket matrix coordinate integer general\n"
					: "%%MatrixMarket matrix coordinate rational general\n");
			}
			else if constexpr (std::is_same_v<T, ulong> || std::is_same_v<T, int_t>) {
				st << "%%MatrixMarket matrix coordinate integer general\n";
			}
			st << mat.nrow << ' ' << mat.ncol << ' ' << mat.nnz() << '\n';
			break;
		}
		case SPARSE_FILE_TYPE_SMS: {
			char type_char =
				std::is_same_v<T, rat_t> ? 'Q' :
				(std::is_same_v<T, ulong> || std::is_same_v<T, int_t>) ? 'M' : '\0';
			if (type_char == '\0') {
				return;
			}
			st << mat.nrow << ' ' << mat.ncol << ' ' << type_char << '\n';
			break;
		}
		default:
			return;
		}

		char num_buf[32];
		std::string line_buf;
		line_buf.reserve(mat.nnz() * 32);

		for (size_t i = 0; i < mat.nrow; ++i) {
			for (auto [ind, val] : mat[i]) {
				if (val == 0) continue;

				auto [ptr1, ec1] = std::to_chars(num_buf, num_buf + sizeof(num_buf), i + 1);
				line_buf.append(num_buf, ptr1);
				line_buf.push_back(' ');

				auto [ptr2, ec2] = std::to_chars(num_buf, num_buf + sizeof(num_buf), ind + 1);
				line_buf.append(num_buf, ptr2);
				line_buf.push_back(' ');

				if constexpr (std::is_integral_v<T>) {
					auto [ptr3, ec3] = std::to_chars(num_buf, num_buf + sizeof(num_buf), val);
					line_buf.append(num_buf, ptr3);
				}
				else if constexpr (std::is_same_v<T, rat_t> || std::is_same_v<T, int_t>) {
					line_buf += val.get_str();
				}

				line_buf.push_back('\n');
			}
		}

		st.write(line_buf.data(), line_buf.size());

		if (type == SPARSE_FILE_TYPE_SMS) {
			st << "0 0 0\n";
		}
	}
}

#endif

