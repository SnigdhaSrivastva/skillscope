// SkillScope C++ BM25 retriever.
// A small, dependency-free inverted index exposed through a C API so Python can load it with ctypes.
// Documents and queries arrive pre-tokenized as space-separated tokens (tokenization lives in Python
// so both the Python and C++ retrievers see identical tokens).
//
// Build:  g++ -O3 -std=c++17 -shared -fPIC cpp/bm25.cpp -o build/libbm25.so
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Posting {
    int doc;
    int tf;
};

struct Index {
    std::unordered_map<std::string, std::vector<Posting>> postings;
    std::vector<int> doc_len;
    double avg_len = 0.0;
    double k1 = 1.2;
    double b = 0.75;
    // scratch buffers reused across queries to avoid per-query allocation
    std::vector<float> scores;
    std::vector<int> touched;
};

std::vector<std::string> split(const char* text) {
    std::vector<std::string> out;
    std::istringstream ss(text);
    std::string tok;
    while (ss >> tok) out.push_back(tok);
    return out;
}

}  // namespace

extern "C" {

void* bm25_create(double k1, double b) {
    auto* idx = new Index();
    idx->k1 = k1;
    idx->b = b;
    return idx;
}

// Add one document; returns its id (ids are assigned in insertion order).
int bm25_add(void* handle, const char* tokens) {
    auto* idx = static_cast<Index*>(handle);
    int id = static_cast<int>(idx->doc_len.size());
    std::unordered_map<std::string, int> tf;
    auto toks = split(tokens);
    for (auto& t : toks) tf[t]++;
    for (auto& [term, c] : tf) idx->postings[term].push_back({id, c});
    idx->doc_len.push_back(static_cast<int>(toks.size()));
    return id;
}

void bm25_finalize(void* handle) {
    auto* idx = static_cast<Index*>(handle);
    double total = 0;
    for (int l : idx->doc_len) total += l;
    idx->avg_len = idx->doc_len.empty() ? 1.0 : total / idx->doc_len.size();
    idx->scores.assign(idx->doc_len.size(), 0.0f);
    idx->touched.reserve(idx->doc_len.size());
}

// Score the query and write the top-k (doc id, score) pairs. Returns how many were written.
int bm25_query(void* handle, const char* tokens, int k, int* out_ids, float* out_scores) {
    auto* idx = static_cast<Index*>(handle);
    const double N = static_cast<double>(idx->doc_len.size());
    idx->touched.clear();
    auto toks = split(tokens);
    std::sort(toks.begin(), toks.end());
    toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
    for (auto& t : toks) {
        auto it = idx->postings.find(t);
        if (it == idx->postings.end()) continue;
        const auto& plist = it->second;
        double df = static_cast<double>(plist.size());
        double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
        for (const auto& p : plist) {
            double len_norm = idx->k1 * (1.0 - idx->b + idx->b * idx->doc_len[p.doc] / idx->avg_len);
            double s = idf * (p.tf * (idx->k1 + 1.0)) / (p.tf + len_norm);
            if (idx->scores[p.doc] == 0.0f) idx->touched.push_back(p.doc);
            idx->scores[p.doc] += static_cast<float>(s);
        }
    }
    int n = std::min<int>(k, static_cast<int>(idx->touched.size()));
    std::partial_sort(idx->touched.begin(), idx->touched.begin() + n, idx->touched.end(),
                      [&](int a, int b2) {
                          if (idx->scores[a] != idx->scores[b2]) return idx->scores[a] > idx->scores[b2];
                          return a < b2;
                      });
    for (int i = 0; i < n; ++i) {
        out_ids[i] = idx->touched[i];
        out_scores[i] = idx->scores[idx->touched[i]];
    }
    for (int d : idx->touched) idx->scores[d] = 0.0f;  // reset scratch
    return n;
}

int bm25_size(void* handle) { return static_cast<int>(static_cast<Index*>(handle)->doc_len.size()); }

void bm25_free(void* handle) { delete static_cast<Index*>(handle); }

}  // extern "C"
