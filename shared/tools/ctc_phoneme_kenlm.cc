// Native C++ Lexicon-Constrained CTC Prefix Beam Search with KenLM (3g/5g).
//
// Features:
//   - Direct link against libkenlm.a (zero Kaldi/OpenFST/Flashlight dependency)
//   - Single shared read-only KenLM binary (e.g. 1.75 GB G5.trie.bin) across OpenMP threads
//   - Pronunciation trie with bottom-up MAX unigram LM smearing (lookahead)
//   - Exact CTC prefix log-sum-exp merging keyed by full word-sequence ID + trie node
//   - Optional per-(lm_state, node) beam cap for wide search + diverse true top-N n-best
//   - Blank penalty (-log(blank_penalty)), optional free word-boundary closing, EOS scoring
//   - Emits opt_rescore.py-compatible nbest.tsv (key, rank, ac_logp, raw_lm_logp, hyp)
//
// Compile in WSL:
//   g++ -O3 -std=c++17 -fopenmp -DKENLM_MAX_ORDER=6 \
//     -I$HOME/kenlm ctc_phoneme_kenlm.cc \
//     $HOME/kenlm/build/lib/libkenlm.a $HOME/kenlm/build/lib/libkenlm_util.a \
//     -lz -lbz2 -llzma -lpthread -o ~/bin/ctc_phoneme_kenlm

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lm/model.hh"
#include "lm/virtual_interface.hh"

namespace {

constexpr float NEG_INF = -1e30f;
constexpr int BLANK_ID = 0;
constexpr int SEP_ID = 40;
constexpr int NUM_CLASSES = 41;

inline float ladd(float a, float b) {
  if (a <= NEG_INF * 0.5f) return b;
  if (b <= NEG_INF * 0.5f) return a;
  if (a < b) std::swap(a, b);
  float d = b - a;
  if (d < -30.0f) return a;
  return a + std::log1pf(std::exp(d));
}

inline uint64_t hash_bytes(const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

struct TrieNode {
  int last_ph = 0;
  float max_unigram = NEG_INF;
  std::vector<std::pair<uint8_t, int>> children;
  std::vector<lm::WordIndex> words;

  int find_child(uint8_t ph) const {
    for (const auto& kv : children) {
      if (kv.first == ph) return kv.second;
    }
    return -1;
  }

  int get_or_add_child(uint8_t ph, std::vector<TrieNode>& nodes) {
    int c = find_child(ph);
    if (c >= 0) return c;
    int nid = static_cast<int>(nodes.size());
    nodes.emplace_back();
    nodes[nid].last_ph = ph;
    // Note: caller must re-fetch parent ref if vector reallocated; so add via index.
    return nid;
  }
};

struct LexiconTrie {
  std::vector<TrieNode> nodes;
  std::unordered_map<lm::WordIndex, std::string> id_to_word;
  std::unordered_map<lm::WordIndex, float> unigram_lp;
  size_t n_prons = 0;
  size_t n_words = 0;

  void build(const std::string& lex_path, const lm::base::Model& model) {
    nodes.clear();
    nodes.reserve(250000);
    nodes.emplace_back();  // node 0 = root
    nodes[0].last_ph = 0;

    const lm::base::Vocabulary& vocab = model.BaseVocabulary();
    lm::ngram::State null_st, out_st;
    model.NullContextWrite(&null_st);

    std::ifstream fin(lex_path);
    if (!fin) {
      std::cerr << "ERROR: cannot open lexicon " << lex_path << "\n";
      std::exit(1);
    }

    std::string line;
    while (std::getline(fin, line)) {
      std::istringstream iss(line);
      std::string word;
      if (!(iss >> word)) continue;
      lm::WordIndex wid = vocab.Index(word);
      if (wid == vocab.NotFound()) continue;

      std::vector<uint8_t> pron;
      int pid;
      while (iss >> pid) {
        if (pid >= 1 && pid <= 39) {
          pron.push_back(static_cast<uint8_t>(pid));
        }
      }
      if (pron.empty()) continue;

      if (unigram_lp.find(wid) == unigram_lp.end()) {
        float u = model.BaseScore(&null_st, wid, &out_st);
        unigram_lp[wid] = u;
        id_to_word[wid] = word;
        n_words++;
      }

      int cur = 0;
      for (uint8_t ph : pron) {
        int nxt = nodes[cur].find_child(ph);
        if (nxt < 0) {
          nxt = static_cast<int>(nodes.size());
          nodes.emplace_back();
          nodes[nxt].last_ph = ph;
          nodes[cur].children.emplace_back(ph, nxt);
        }
        cur = nxt;
      }
      auto& wlist = nodes[cur].words;
      if (std::find(wlist.begin(), wlist.end(), wid) == wlist.end()) {
        wlist.push_back(wid);
      }
      n_prons++;
    }

    // Bottom-up MAX unigram smearing (nodes are in topological parent<child order).
    for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i) {
      float mx = NEG_INF;
      for (lm::WordIndex wid : nodes[i].words) {
        float u = unigram_lp[wid];
        if (u > mx) mx = u;
      }
      for (const auto& kv : nodes[i].children) {
        float cu = nodes[kv.second].max_unigram;
        if (cu > mx) mx = cu;
      }
      nodes[i].max_unigram = mx;
    }
    nodes[0].max_unigram = 0.0f;
  }
};

struct WordHistNode {
  int parent;
  lm::WordIndex wid;
};

struct BeamState {
  int seq_id;
  int node_id;
  float p_nb;
  float p_b;
  lm::ngram::State lm_state;
  uint64_t lm_hash;
  float raw_lm;
  int nwords;
};

struct Config {
  std::string lm_path;
  std::string lex_path;
  std::string trials_bin;
  std::string out_final;
  std::string out_nbest;
  float ac_scale = 0.325f;
  float blank_penalty = 90.0f;
  float word_bonus = 0.0f;
  float sil_bonus = 0.0f;
  float smear_weight = 1.0f;
  float free_close_penalty = 100.0f;  // >= 99 disables free boundary
  int boundary_mode = 1;              // 0=strict, 1=blank, 2=free
  int beam = 500;
  float beam_margin = 17.0f;
  int topk = 12;
  float phone_margin = 15.0f;
  int max_per_ctx = 8;                // 0 = unlimited
  int nbest = 100;
  int threads = 16;
  int limit = 0;
  bool lazy_load = false;
};

struct TrialInput {
  std::string key;
  int T = 0;
  int C = 0;
  std::vector<float> logp;
};

struct CandOut {
  int seq_id;
  float ac_logp;
  float raw_lm;
  float score;
  std::string text;
};

struct TrialResult {
  std::string key;
  double ms = 0.0;
  std::vector<CandOut> cands;
};

std::vector<TrialInput> load_trials_bin(const std::string& path, int limit) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin) {
    std::cerr << "ERROR: cannot open trials bin " << path << "\n";
    std::exit(1);
  }
  uint32_t magic = 0, n = 0;
  fin.read(reinterpret_cast<char*>(&magic), 4);
  fin.read(reinterpret_cast<char*>(&n), 4);
  if (magic != 0x4B4C4D31U) {
    std::cerr << "ERROR: bad magic in " << path << "\n";
    std::exit(1);
  }
  if (limit > 0 && static_cast<uint32_t>(limit) < n) {
    n = static_cast<uint32_t>(limit);
  }
  std::vector<TrialInput> out(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t klen = 0, T = 0, C = 0;
    fin.read(reinterpret_cast<char*>(&klen), 4);
    out[i].key.resize(klen);
    fin.read(&out[i].key[0], klen);
    fin.read(reinterpret_cast<char*>(&T), 4);
    fin.read(reinterpret_cast<char*>(&C), 4);
    out[i].T = static_cast<int>(T);
    out[i].C = static_cast<int>(C);
    out[i].logp.resize(static_cast<size_t>(T) * C);
    fin.read(reinterpret_cast<char*>(out[i].logp.data()),
             static_cast<std::streamsize>(out[i].logp.size() * sizeof(float)));
  }
  return out;
}

TrialResult decode_one(const TrialInput& tr, const lm::base::Model& model,
                       const LexiconTrie& trie, const Config& cfg) {
  auto t0 = std::chrono::steady_clock::now();
  const size_t state_size = model.StateSize();
  const lm::WordIndex eos_id = model.BaseVocabulary().EndSentence();
  const float log_bp = (cfg.blank_penalty > 0.0f) ? std::log(cfg.blank_penalty) : 0.0f;
  const bool allow_free = (cfg.boundary_mode != 0 && cfg.free_close_penalty < 99.0f);

  std::vector<WordHistNode> hist;
  hist.reserve(8192);
  hist.push_back({-1, 0});  // seq_id 0 = empty

  std::unordered_map<uint64_t, int> seq_intern;
  seq_intern.reserve(8192);
  auto intern_seq = [&](int parent, lm::WordIndex wid) -> int {
    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(parent)) << 32) |
                 static_cast<uint64_t>(static_cast<uint32_t>(wid));
    auto it = seq_intern.find(k);
    if (it != seq_intern.end()) return it->second;
    int id = static_cast<int>(hist.size());
    hist.push_back({parent, wid});
    seq_intern.emplace(k, id);
    return id;
  };

  auto reconstruct_text = [&](int seq_id) -> std::string {
    std::vector<lm::WordIndex> wids;
    int cur = seq_id;
    while (cur > 0) {
      wids.push_back(hist[cur].wid);
      cur = hist[cur].parent;
    }
    std::string s;
    for (int i = static_cast<int>(wids.size()) - 1; i >= 0; --i) {
      if (!s.empty()) s.push_back(' ');
      auto it = trie.id_to_word.find(wids[i]);
      if (it != trie.id_to_word.end()) s += it->second;
    }
    return s;
  };

  std::vector<BeamState> beams;
  beams.reserve(cfg.beam * 2);
  {
    BeamState init;
    init.seq_id = 0;
    init.node_id = 0;
    init.p_nb = NEG_INF;
    init.p_b = 0.0f;
    model.BeginSentenceWrite(&init.lm_state);
    init.lm_hash = hash_bytes(&init.lm_state, state_size);
    init.raw_lm = 0.0f;
    init.nwords = 0;
    beams.push_back(init);
  }

  std::vector<BeamState> next_vec;
  next_vec.reserve(cfg.beam * 8);
  std::unordered_map<uint64_t, int> next_idx;
  next_idx.reserve(cfg.beam * 8);

  auto push_state = [&](int seq_id, int node_id, float add_nb, float add_b,
                        const lm::ngram::State& lm_st, uint64_t lm_h,
                        float raw_lm, int nwords) {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(seq_id)) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(node_id));
    auto it = next_idx.find(key);
    if (it == next_idx.end()) {
      int idx = static_cast<int>(next_vec.size());
      next_idx.emplace(key, idx);
      next_vec.push_back({seq_id, node_id, add_nb, add_b, lm_st, lm_h, raw_lm, nwords});
    } else {
      BeamState& cur = next_vec[it->second];
      cur.p_nb = ladd(cur.p_nb, add_nb);
      cur.p_b = ladd(cur.p_b, add_b);
    }
  };

  std::vector<std::pair<float, int>> active_phones;
  active_phones.reserve(39);
  std::vector<std::pair<float, int>> scored;
  scored.reserve(cfg.beam * 8);
  std::unordered_map<uint64_t, int> ctx_counts;
  ctx_counts.reserve(cfg.beam * 2);

  for (int t = 0; t < tr.T; ++t) {
    const float* row = &tr.logp[static_cast<size_t>(t) * NUM_CLASSES];
    const float lp_blank = row[BLANK_ID] - log_bp;
    const float lp_sep = row[SEP_ID] + cfg.sil_bonus;

    // Select active phones for this frame.
    active_phones.clear();
    float best_ph = NEG_INF;
    for (int p = 1; p < SEP_ID; ++p) {
      if (row[p] > best_ph) best_ph = row[p];
    }
    const float ph_cut = best_ph - cfg.phone_margin;
    for (int p = 1; p < SEP_ID; ++p) {
      if (row[p] >= ph_cut) {
        active_phones.emplace_back(row[p], p);
      }
    }
    if (static_cast<int>(active_phones.size()) > cfg.topk) {
      std::nth_element(active_phones.begin(),
                       active_phones.begin() + cfg.topk,
                       active_phones.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      active_phones.resize(cfg.topk);
    }

    next_vec.clear();
    next_idx.clear();

    for (const BeamState& st : beams) {
      const float tot = ladd(st.p_nb, st.p_b);
      const TrieNode& node = trie.nodes[st.node_id];

      // 1) Blank transition
      push_state(st.seq_id, st.node_id, NEG_INF, tot + lp_blank,
                 st.lm_state, st.lm_hash, st.raw_lm, st.nwords);

      // 2) Separator / SIL transition
      if (st.node_id == 0) {
        push_state(st.seq_id, 0, tot + lp_sep, NEG_INF,
                   st.lm_state, st.lm_hash, st.raw_lm, st.nwords);
      } else if (!node.words.empty()) {
        for (lm::WordIndex wid : node.words) {
          lm::ngram::State nst;
          float delta = model.BaseScore(&st.lm_state, wid, &nst);
          uint64_t nh = hash_bytes(&nst, state_size);
          int nseq = intern_seq(st.seq_id, wid);
          push_state(nseq, 0, tot + lp_sep, NEG_INF,
                     nst, nh, st.raw_lm + delta, st.nwords + 1);
        }
      }

      // 3) Phoneme transitions
      for (const auto& ph_kv : active_phones) {
        const float lp = ph_kv.first;
        const uint8_t p = static_cast<uint8_t>(ph_kv.second);
        const int child = node.find_child(p);

        if (p == node.last_ph) {
          // CTC repeat of current phone (non-blank mass only)
          if (st.p_nb > NEG_INF * 0.5f) {
            push_state(st.seq_id, st.node_id, st.p_nb + lp, NEG_INF,
                       st.lm_state, st.lm_hash, st.raw_lm, st.nwords);
          }
          // Geminate child requires blank separation
          if (child >= 0 && st.p_b > NEG_INF * 0.5f) {
            push_state(st.seq_id, child, st.p_b + lp, NEG_INF,
                       st.lm_state, st.lm_hash, st.raw_lm, st.nwords);
          }
        } else if (child >= 0) {
          push_state(st.seq_id, child, tot + lp, NEG_INF,
                     st.lm_state, st.lm_hash, st.raw_lm, st.nwords);
        }

        // Optional free boundary (close word without SIL and start next word with p)
        if (allow_free && st.node_id != 0 && !node.words.empty()) {
          const int ch2 = trie.nodes[0].find_child(p);
          if (ch2 >= 0) {
            float mass = (p == node.last_ph || cfg.boundary_mode == 1) ? st.p_b : tot;
            if (mass > NEG_INF * 0.5f) {
              float ac_trans = mass + lp - cfg.free_close_penalty;
              for (lm::WordIndex wid : node.words) {
                lm::ngram::State nst;
                float delta = model.BaseScore(&st.lm_state, wid, &nst);
                uint64_t nh = hash_bytes(&nst, state_size);
                int nseq = intern_seq(st.seq_id, wid);
                push_state(nseq, ch2, ac_trans, NEG_INF,
                           nst, nh, st.raw_lm + delta, st.nwords + 1);
              }
            }
          }
        }
      }
    }

    if (next_vec.empty()) break;

    // Score and prune beams.
    scored.clear();
    float best_sc = NEG_INF;
    for (int i = 0; i < static_cast<int>(next_vec.size()); ++i) {
      const BeamState& s = next_vec[i];
      float ac = ladd(s.p_nb, s.p_b);
      float lookahead = (s.node_id != 0)
                            ? cfg.smear_weight * (trie.nodes[s.node_id].max_unigram + cfg.word_bonus)
                            : 0.0f;
      float sc = cfg.ac_scale * ac + s.raw_lm + cfg.word_bonus * s.nwords + lookahead;
      if (sc > best_sc) best_sc = sc;
      scored.emplace_back(sc, i);
    }

    const float cut = best_sc - cfg.beam_margin;
    std::vector<std::pair<float, int>> kept;
    kept.reserve(scored.size());
    for (const auto& kv : scored) {
      if (kv.first >= cut) kept.push_back(kv);
    }
    std::sort(kept.begin(), kept.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    beams.clear();
    if (cfg.max_per_ctx > 0) {
      ctx_counts.clear();
      for (const auto& kv : kept) {
        const BeamState& s = next_vec[kv.second];
        uint64_t ck = s.lm_hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(s.node_id)) * 0x9E3779B97F4A7C15ULL);
        int& cnt = ctx_counts[ck];
        if (cnt >= cfg.max_per_ctx) continue;
        cnt++;
        beams.push_back(s);
        if (static_cast<int>(beams.size()) >= cfg.beam) break;
      }
    } else {
      int nkeep = std::min(static_cast<int>(kept.size()), cfg.beam);
      for (int i = 0; i < nkeep; ++i) {
        beams.push_back(next_vec[kept[i].second]);
      }
    }
  }

  // Finalize: close open word-ends if needed, add </s>, dedup by seq_id.
  struct FinalAgg {
    float ac = NEG_INF;
    float raw_lm = 0.0f;
    int nwords = 0;
  };
  std::unordered_map<int, FinalAgg> final_map;
  final_map.reserve(beams.size() * 2);

  auto add_final = [&](int seq_id, float ac, float raw_lm, int nwords) {
    auto it = final_map.find(seq_id);
    if (it == final_map.end()) {
      final_map.emplace(seq_id, FinalAgg{ac, raw_lm, nwords});
    } else {
      it->second.ac = ladd(it->second.ac, ac);
    }
  };

  for (const BeamState& st : beams) {
    const float tot = ladd(st.p_nb, st.p_b);
    if (st.node_id == 0) {
      lm::ngram::State end_st;
      float eos = model.BaseScore(&st.lm_state, eos_id, &end_st);
      add_final(st.seq_id, tot, st.raw_lm + eos, st.nwords);
    } else {
      const TrieNode& node = trie.nodes[st.node_id];
      for (lm::WordIndex wid : node.words) {
        lm::ngram::State nst, end_st;
        float delta = model.BaseScore(&st.lm_state, wid, &nst);
        float eos = model.BaseScore(&nst, eos_id, &end_st);
        int nseq = intern_seq(st.seq_id, wid);
        add_final(nseq, tot, st.raw_lm + delta + eos, st.nwords + 1);
      }
    }
  }

  TrialResult res;
  res.key = tr.key;
  res.cands.reserve(final_map.size());
  for (const auto& kv : final_map) {
    const FinalAgg& fa = kv.second;
    float sc = cfg.ac_scale * fa.ac + fa.raw_lm + cfg.word_bonus * fa.nwords;
    res.cands.push_back({kv.first, fa.ac, fa.raw_lm, sc, ""});
  }
  std::sort(res.cands.begin(), res.cands.end(),
            [](const CandOut& a, const CandOut& b) { return a.score > b.score; });
  if (static_cast<int>(res.cands.size()) > cfg.nbest) {
    res.cands.resize(cfg.nbest);
  }
  for (auto& c : res.cands) {
    c.text = reconstruct_text(c.seq_id);
  }
  auto t1 = std::chrono::steady_clock::now();
  res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

void parse_args(int argc, char** argv, Config& cfg) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--lm") cfg.lm_path = next();
    else if (a == "--lexicon") cfg.lex_path = next();
    else if (a == "--trials-bin") cfg.trials_bin = next();
    else if (a == "--out-final") cfg.out_final = next();
    else if (a == "--out-nbest") cfg.out_nbest = next();
    else if (a == "--ac-scale") cfg.ac_scale = std::stof(next());
    else if (a == "--blank-penalty") cfg.blank_penalty = std::stof(next());
    else if (a == "--word-bonus") cfg.word_bonus = std::stof(next());
    else if (a == "--sil-bonus") cfg.sil_bonus = std::stof(next());
    else if (a == "--smear") cfg.smear_weight = std::stof(next());
    else if (a == "--free-close-penalty") cfg.free_close_penalty = std::stof(next());
    else if (a == "--boundary") {
      std::string m = next();
      if (m == "strict") cfg.boundary_mode = 0;
      else if (m == "blank") cfg.boundary_mode = 1;
      else if (m == "free") cfg.boundary_mode = 2;
      else { std::cerr << "Unknown boundary: " << m << "\n"; std::exit(1); }
    }
    else if (a == "--beam") cfg.beam = std::stoi(next());
    else if (a == "--beam-margin") cfg.beam_margin = std::stof(next());
    else if (a == "--topk") cfg.topk = std::stoi(next());
    else if (a == "--phone-margin") cfg.phone_margin = std::stof(next());
    else if (a == "--max-per-ctx") cfg.max_per_ctx = std::stoi(next());
    else if (a == "--nbest") cfg.nbest = std::stoi(next());
    else if (a == "--threads") cfg.threads = std::stoi(next());
    else if (a == "--limit") cfg.limit = std::stoi(next());
    else if (a == "--lazy") cfg.lazy_load = true;
    else {
      std::cerr << "Unknown arg: " << a << "\n";
      std::exit(1);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg;
  parse_args(argc, argv, cfg);
  if (cfg.lm_path.empty() || cfg.lex_path.empty() || cfg.trials_bin.empty() ||
      cfg.out_final.empty()) {
    std::cerr << "Usage: ctc_phoneme_kenlm --lm G5.trie.bin --lexicon lexicon_numbers.txt "
                 "--trials-bin trials.bin --out-final final.tsv [--out-nbest nbest.tsv] ...\n";
    return 1;
  }

  auto t_load0 = std::chrono::steady_clock::now();
  lm::ngram::Config lm_cfg;
  lm_cfg.load_method = cfg.lazy_load ? util::LAZY : util::POPULATE_OR_READ;
  std::unique_ptr<lm::base::Model> model(lm::ngram::LoadVirtual(cfg.lm_path.c_str(), lm_cfg));
  auto t_load1 = std::chrono::steady_clock::now();

  LexiconTrie trie;
  trie.build(cfg.lex_path, *model);
  auto t_trie = std::chrono::steady_clock::now();

  // Sanity check unigram unit (nats check on "THE").
  float the_uni = 0.0f;
  {
    lm::WordIndex wid = model->BaseVocabulary().Index("THE");
    auto it = trie.unigram_lp.find(wid);
    if (it != trie.unigram_lp.end()) the_uni = it->second;
  }

  auto trials = load_trials_bin(cfg.trials_bin, cfg.limit);
  std::cerr << "[ctc_phoneme_kenlm] LM order=" << static_cast<int>(model->Order())
            << " load=" << std::chrono::duration<double>(t_load1 - t_load0).count() << "s"
            << " trie=" << std::chrono::duration<double>(t_trie - t_load1).count() << "s"
            << " nodes=" << trie.nodes.size()
            << " words=" << trie.n_words
            << " prons=" << trie.n_prons
            << " unigram(THE)=" << the_uni
            << " trials=" << trials.size()
            << " threads=" << cfg.threads << "\n";

  std::vector<TrialResult> results(trials.size());
  auto t_dec0 = std::chrono::steady_clock::now();

  omp_set_num_threads(cfg.threads);
  #pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < static_cast<int>(trials.size()); ++i) {
    results[i] = decode_one(trials[i], *model, trie, cfg);
  }

  auto t_dec1 = std::chrono::steady_clock::now();
  double wall_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
  double sum_ms = 0.0;
  size_t sum_frames = 0;
  size_t sum_cands = 0;
  size_t empty_cnt = 0;
  for (size_t i = 0; i < results.size(); ++i) {
    sum_ms += results[i].ms;
    sum_frames += trials[i].T;
    sum_cands += results[i].cands.size();
    if (results[i].cands.empty()) empty_cnt++;
  }
  std::cerr << "[ctc_phoneme_kenlm] decoded " << results.size() << " trials in "
            << wall_s << "s wall ("
            << (results.empty() ? 0.0 : sum_ms / results.size()) << " ms/trial CPU, "
            << (sum_frames ? sum_ms / sum_frames : 0.0) << " ms/frame CPU, "
            << (results.empty() ? 0.0 : static_cast<double>(sum_cands) / results.size())
            << " avg cands, " << empty_cnt << " empty)\n";

  std::ofstream ffin(cfg.out_final);
  for (const auto& r : results) {
    if (r.cands.empty()) {
      ffin << r.key << "\t\t0\t0\t0\t0\t" << r.ms << "\n";
    } else {
      const auto& top = r.cands[0];
      ffin << r.key << "\t" << top.text << "\t" << top.ac_logp << "\t"
           << top.raw_lm << "\t" << top.score << "\t" << r.cands.size()
           << "\t" << r.ms << "\n";
    }
  }

  if (!cfg.out_nbest.empty()) {
    std::ofstream fnb(cfg.out_nbest);
    for (const auto& r : results) {
      for (size_t k = 0; k < r.cands.size(); ++k) {
        const auto& c = r.cands[k];
        fnb << r.key << "\t" << k << "\t" << c.ac_logp << "\t"
            << c.raw_lm << "\t" << c.text << "\n";
      }
    }
  }
  return 0;
}
