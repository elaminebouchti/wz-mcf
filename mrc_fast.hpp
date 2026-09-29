#pragma once

/* mrc_fast.hpp

optimized reimplementation of Wallacher's min-ratio cycle canceling
(the comparison solver `mrc.hpp`, class MinRatCycleCanceling),
porting the engineering layer that was developed for the W-Z interior
point method (`wallacher_zimmermann.hpp`):

  1. static residual topology both residual copies of every free arc
     are created once; a direction with zero residual capacity is not
     erased from the graph but masked with an infinite weight.  The
     original erases/re-adds LEMON arcs after every cancellation.
  2. lazy parametric weights the Dinkelbach probe weight
     c(a) - lambda / rescap(a) is computed inside the weight map's
     operator[], so a probe touches only the arcs the negative-cycle
     scan visits instead of materializing an O(m) map first.
  3. truncated Dinkelbach the refinement after the first hit is
     capped at probeCap probes with a 5%-marginal early break
     (approximate min-ratio cycles preserve the O(m log(mCU))
     cancellation bound up to a constant).  Optimality is still
     certified only by a MISS of the lambda = 0 probe (no negative-cost
     cycle), exactly as in the original.  A WARM START (beginning the
     search at half the previous depth) was implemented and measured
     net negativ (up to 2.7x slower on goto_1024): a deep first probe
     often misses, and misses are full Bellman-Ford sweeps, while a
     probe at 0 always hits early and cheaply.  The knob remains for
     the ablation, default off.
  4. SPANNING-TREE fundamental-cycle oracle with batching a minimum
     spanning tree w.r.t. the symmetrized weight 1/resfwd + 1/resbwd
     ranks all fundamental cycles by their exact Wallacher ratio via
     root-path prefix sums (cost telescopes without the LCA; the
     direction-dependent weights use per-direction prefix sums and a
     cached LCA).  Up to batch tree-edge-disjoint cycles are canceled
     per scan, each re-verified exactly before it is applied.  Full
     Bellman-Ford probes remain the fallback and the only source of
     optimality certificates.

flows stay integral throughout (NetworkSimplex start, bottleneck
augmentations), so the returned optimum is exact for integer data.

how to use:
    MinRatCycleCancelingFast mrc(g, lower, capacity, cost, supply);
    if (mrc.run() == MinRatCycleCancelingFast::Status::Optimal)
        std::cout << mrc.get_flow_cost();
ablation knobs: treeOracle(bool), warmStart(bool), probeCap(int),
                rebuildPeriod(int), batch(int).

*/

#include <lemon/core.h>
#include <lemon/list_graph.h>
#include <lemon/network_simplex.h>
#include <lemon/path.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <vector>

#include "bfcf_negative_cycle.hpp"

class MinRatCycleCancelingFast {
public:
    using Graph = lemon::ListDigraph;
    using Node  = Graph::Node;
    using Arc   = Graph::Arc;

    enum class Status { Optimal, Infeasible, IterationLimit };

    // public counters (benchmarking): outer iterations, individual cycle
    // cancellations, Bellman-Ford probes
    int       iterations    = 0;
    long long cancellations = 0;
    long long probes        = 0;

    MinRatCycleCancelingFast(const Graph& g,
                             const Graph::ArcMap<double>& lower,
                             const Graph::ArcMap<double>& capacity,
                             const Graph::ArcMap<double>& cost,
                             const Graph::NodeMap<double>& supply)
        : g_(g), lower_(lower), capacity_(capacity), cost_(cost),
          supply_(supply), flow_(g, 0.0), rnode_(g),
          rfwdArc_(g), rbwdArc_(g), rorig_(rg_), rfwd_(rg_) {}

    //  knobs
    MinRatCycleCancelingFast& treeOracle(bool b)    { tree_ = b;    return *this; }
    MinRatCycleCancelingFast& warmStart(bool b)     { warm_ = b;    return *this; }
    MinRatCycleCancelingFast& probeCap(int k)       { probeCap_ = k; return *this; }
    MinRatCycleCancelingFast& rebuildPeriod(int k)  { period_ = k;  return *this; }
    MinRatCycleCancelingFast& batch(int k)          { batch_ = k;   return *this; }
    MinRatCycleCancelingFast& maxIterations(int k)  { maxIter_ = k; return *this; }

    double flow(Arc e) const { return flow_[e]; }
    double get_flow_cost() const {
        double total = 0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            total += cost_[e] * flow_[e];
        return total;
    }

    Status run() {
        iterations = 0; cancellations = 0; probes = 0;

        // feasible start: zero-cost NetworkSimplex (as in the original)
        {
            Graph::ArcMap<double> zero(g_, 0.0);
            lemon::NetworkSimplex<Graph, double, double> ns(g_);
            ns.lowerMap(lower_).upperMap(capacity_).costMap(zero)
              .supplyMap(supply_);
            if (ns.run() != lemon::NetworkSimplex<Graph, double, double>::OPTIMAL)
                return Status::Infeasible;
            for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
                flow_[e] = ns.flow(e);
        }

        buildResidual_();

        double lamWarm = 0.0;                  // previous certified depth
        std::vector<Arc> cyc;

        while (iterations < maxIter_) {
            ++iterations;

            //  tree oracle first: cancels without any BF sweep
            if (tree_) {
                if (treeBatch_() > 0) continue;
                treeAge_ = 1 << 30;            // scan found nothing: stale
            }

            //  Bellman-Ford search (warm-started truncated Dinkelbach)
            double lam = warm_ ? 0.5 * lamWarm : 0.0;
            bool hit;
            while (true) {
                hit = probe_(lam, cyc);
                if (hit) break;
                if (lam == 0.0) return Status::Optimal;   // certified
                lam = (std::fabs(lam) < 1e-9) ? 0.0 : lam * 0.25;
            }
            double r = ratioOf_(cyc);
            std::vector<Arc> cur;
            for (int k = 0; k < probeCap_; ++k) {         // Dinkelbach
                if (!probe_(r, cur)) break;               // r is optimal-ish
                const double rn = ratioOf_(cur);
                if (rn >= r) break;                       // numerical noise
                const bool marginal = rn > r - 0.05 * std::fabs(r);
                cyc = cur; r = rn;
                if (marginal) break;
            }
            lamWarm = r;
            cancel_(cyc);
        }
        return Status::IterationLimit;
    }

private:
    //  problem data
    const Graph& g_;
    const Graph::ArcMap<double>&  lower_;
    const Graph::ArcMap<double>&  capacity_;
    const Graph::ArcMap<double>&  cost_;
    const Graph::NodeMap<double>& supply_;
    Graph::ArcMap<double> flow_;

    //  static residual graph
    Graph rg_;
    std::vector<Node>     rroots_;
    Graph::NodeMap<Node>  rnode_;
    Graph::ArcMap<Arc>    rfwdArc_, rbwdArc_;   // g arc -> residual copies
    Graph::ArcMap<Arc>    rorig_;               // rg arc -> g arc
    Graph::ArcMap<bool>   rfwd_;
    std::vector<double>   rcap_;                // by rg arc id: residual cap
    std::vector<double>   rcost_;               // by rg arc id: +-cost
    std::vector<int>      rrev_;                // by rg arc id: reverse copy id
    std::vector<Arc>      rarc_;                // rg arc id -> rg arc

    static constexpr double kBig  = 1e18;       // masked (dead) direction
    static constexpr double kEps  = 1e-9;

    //  knobs
    bool tree_ = true, warm_ = false;
    int  probeCap_ = 2, period_ = 16, batch_ = 16;
    int  maxIter_  = 100000000;

    //  tree state
    std::vector<Arc>  tParentArc_;              // per node id (orig arc)
    std::vector<int>  tParentUp_;               // child->parent uses fwd copy
    std::vector<int>  tParent_, tDepth_;
    std::vector<Node> tOrder_;
    std::vector<Arc>  tOffTree_;
    std::vector<int>  tOffLca_;
    int treeAge_ = 1 << 30;

    void buildResidual_() {
        rg_.clear(); rroots_.clear();
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            rnode_[v] = rg_.addNode();
            rroots_.push_back(rnode_[v]);
        }
        int cnt = 0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (capacity_[e] - lower_[e] > kEps) cnt += 2;
        rcap_.assign(cnt + 2, 0.0); rcost_.assign(cnt + 2, 0.0);
        rrev_.assign(cnt + 2, -1);  rarc_.assign(cnt + 2, lemon::INVALID);
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (capacity_[e] - lower_[e] <= kEps) {
                rfwdArc_[e] = lemon::INVALID; rbwdArc_[e] = lemon::INVALID;
                continue;
            }
            Arc f = rg_.addArc(rnode_[g_.source(e)], rnode_[g_.target(e)]);
            Arc b = rg_.addArc(rnode_[g_.target(e)], rnode_[g_.source(e)]);
            rorig_[f] = e; rfwd_[f] = true;
            rorig_[b] = e; rfwd_[b] = false;
            rfwdArc_[e] = f; rbwdArc_[e] = b;
            const int fi = rg_.id(f), bi = rg_.id(b);
            if ((int)rcap_.size() <= std::max(fi, bi)) {
                rcap_.resize(std::max(fi, bi) + 1, 0.0);
                rcost_.resize(rcap_.size(), 0.0);
                rrev_.resize(rcap_.size(), -1);
                rarc_.resize(rcap_.size(), lemon::INVALID);
            }
            rcap_[fi]  = capacity_[e] - flow_[e];
            rcap_[bi]  = flow_[e] - lower_[e];
            rcost_[fi] = cost_[e];  rcost_[bi] = -cost_[e];
            rrev_[fi] = bi; rrev_[bi] = fi;
            rarc_[fi] = f;  rarc_[bi] = b;
        }
        treeAge_ = 1 << 30;
    }

    // lazy parametric weight  c(a) - lambda / rescap(a); dead arcs masked
    struct ParamW {
        typedef double Value;
        const Graph* rg;
        const std::vector<double>* cap;
        const std::vector<double>* cost;
        double lam;
        double operator[](Arc a) const {
            const int id = rg->id(a);
            const double c = (*cap)[id];
            if (c <= kEps) return kBig;
            return (*cost)[id] - lam / c;
        }
    };

    bool probe_(double lam, std::vector<Arc>& cyc) {
        ++probes;
        ParamW w{&rg_, &rcap_, &rcost_, lam};
        long long scans = 0;
        lemon::Path<Graph> p;
        if (!bfcfNegativeCycleRooted(rg_, w, rroots_, &scans, &p))
            return false;
        cyc.clear();
        for (lemon::Path<Graph>::ArcIt a(p); a != lemon::INVALID; ++a)
            cyc.push_back(a);
        return true;
    }

    double ratioOf_(const std::vector<Arc>& cyc) const {
        double c = 0, w = 0;
        for (Arc a : cyc) {
            const int id = rg_.id(a);
            c += rcost_[id];
            w += 1.0 / rcap_[id];
        }
        return c / w;
    }

    void cancel_(const std::vector<Arc>& cyc) {
        double delta = std::numeric_limits<double>::max();
        for (Arc a : cyc) delta = std::min(delta, rcap_[rg_.id(a)]);
        if (delta <= kEps) return;
        for (Arc a : cyc) {
            const int id = rg_.id(a);
            rcap_[id] -= delta;
            rcap_[rrev_[id]] += delta;
            Arc e = rorig_[a];
            flow_[e] += rfwd_[a] ? delta : -delta;
        }
        ++cancellations;
    }

    //  spanning-tree fundamental-cycle oracle
    // MST w.r.t. the symmetrized length 1/resfwd + 1/resbwd (a dead
    // direction contributes kBig, pushing the arc to the back of Kruskal's
    // order. it is only used if needed for connectivity).
    void buildTree_() {
        const int N = g_.maxNodeId() + 1;
        std::vector<Arc> arcs;
        std::vector<double> len;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (rfwdArc_[e] == lemon::INVALID) continue;
            const double cf = rcap_[rg_.id(rfwdArc_[e])];
            const double cb = rcap_[rg_.id(rbwdArc_[e])];
            arcs.push_back(e);
            len.push_back((cf > kEps ? 1.0 / cf : kBig) +
                          (cb > kEps ? 1.0 / cb : kBig));
        }
        std::vector<int> idx(arcs.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return len[a] < len[b]; });

        std::vector<int> uf(N);
        for (int i = 0; i < N; ++i) uf[i] = i;
        std::function<int(int)> find = [&](int v) {
            while (uf[v] != v) { uf[v] = uf[uf[v]]; v = uf[v]; }
            return v;
        };

        std::vector<std::vector<std::pair<Node, Arc>>> adj(N);
        tOffTree_.clear();
        for (int i : idx) {
            Arc e = arcs[i];
            const int a = g_.id(g_.source(e)), b = g_.id(g_.target(e));
            const int ra = find(a), rb = find(b);
            if (ra == rb) { tOffTree_.push_back(e); continue; }
            uf[ra] = rb;
            adj[a].push_back({g_.target(e), e});
            adj[b].push_back({g_.source(e), e});
        }

        tParentArc_.assign(N, lemon::INVALID);
        tParentUp_.assign(N, 0);
        tParent_.assign(N, -1);
        tDepth_.assign(N, 0);
        tOrder_.clear();
        std::vector<char> vis(N, 0);
        for (Graph::NodeIt r(g_); r != lemon::INVALID; ++r) {
            if (vis[g_.id(r)]) continue;
            vis[g_.id(r)] = 1;
            std::deque<Node> bfs{r};
            while (!bfs.empty()) {
                Node v = bfs.front(); bfs.pop_front();
                tOrder_.push_back(v);
                for (const auto& pr : adj[g_.id(v)]) {
                    const int w = g_.id(pr.first);
                    if (vis[w]) continue;
                    vis[w] = 1;
                    tParentArc_[w] = pr.second;
                    tParentUp_[w] = (g_.source(pr.second) == pr.first) ? 1 : 0;
                    tParent_[w] = g_.id(v);
                    tDepth_[w] = tDepth_[g_.id(v)] + 1;
                    bfs.push_back(pr.first);
                }
            }
        }
        tOffLca_.assign(tOffTree_.size(), -1);
        for (size_t i = 0; i < tOffTree_.size(); ++i) {
            int x = g_.id(g_.source(tOffTree_[i]));
            int y = g_.id(g_.target(tOffTree_[i]));
            while (tDepth_[x] > tDepth_[y]) x = tParent_[x];
            while (tDepth_[y] > tDepth_[x]) y = tParent_[y];
            while (x != y) { x = tParent_[x]; y = tParent_[y]; }
            tOffLca_[i] = x;
        }
        treeAge_ = 0;
    }

    // residual copy used when the tree edge below node id v is traversed
    // child->parent (up=true) or parent->child (up=false)
    inline Arc treeCopy_(int v, bool up) const {
        Arc e = tParentArc_[v];
        const bool along = (tParentUp_[v] != 0) == up;
        return along ? rfwdArc_[e] : rbwdArc_[e];
    }

    void treeCycleArcs_(size_t i, bool fwd, std::vector<Arc>& cyc) const {
        Arc e = tOffTree_[i];
        cyc.clear();
        cyc.push_back(fwd ? rfwdArc_[e] : rbwdArc_[e]);
        // traversal continues target -> ... -> lca -> ... -> source (for the
        // forward orientation), reversed roles otherwise
        int a = g_.id(fwd ? g_.target(e) : g_.source(e));
        int b = g_.id(fwd ? g_.source(e) : g_.target(e));
        const int lca = tOffLca_[i];
        std::vector<Arc> down;
        while (a != lca) { cyc.push_back(treeCopy_(a, true));  a = tParent_[a]; }
        while (b != lca) { down.push_back(treeCopy_(b, false)); b = tParent_[b]; }
        for (auto it = down.rbegin(); it != down.rend(); ++it) cyc.push_back(*it);
    }

    int treeBatch_() {
        if (treeAge_ >= period_) buildTree_();
        ++treeAge_;
        const int N = g_.maxNodeId() + 1;

        // prefix sums from the roots: cost child->parent (antisymmetric,
        // telescopes without the LCA) and the two direction-dependent
        // weights
        std::vector<double> CU(N, 0.0), WU(N, 0.0), WD(N, 0.0);
        for (Node v : tOrder_) {
            const int id = g_.id(v), p = tParent_[id];
            if (p < 0) continue;
            Arc up = treeCopy_(id, true), dn = treeCopy_(id, false);
            const double cu = rcap_[rg_.id(up)], cd = rcap_[rg_.id(dn)];
            CU[id] = CU[p] + rcost_[rg_.id(up)];
            WU[id] = WU[p] + (cu > kEps ? 1.0 / cu : kBig);
            WD[id] = WD[p] + (cd > kEps ? 1.0 / cd : kBig);
        }

        struct Cand { double ratio; int idx; bool fwd; };
        std::vector<Cand> cand;
        for (size_t i = 0; i < tOffTree_.size(); ++i) {
            Arc e = tOffTree_[i];
            const int s = g_.id(g_.source(e)), t = g_.id(g_.target(e));
            const int l = tOffLca_[i];
            const double cf = rcap_[rg_.id(rfwdArc_[e])];
            const double cb = rcap_[rg_.id(rbwdArc_[e])];
            const double cWalk = CU[t] - CU[s];         // t -> lca -> s cost
            if (cf > kEps) {
                const double c = rcost_[rg_.id(rfwdArc_[e])] + cWalk;
                const double w = 1.0 / cf + (WU[t] - WU[l]) + (WD[s] - WD[l]);
                if (c < -kEps && w < kBig / 2)
                    cand.push_back({c / w, (int)i, true});
            }
            if (cb > kEps) {
                const double c = rcost_[rg_.id(rbwdArc_[e])] - cWalk;
                const double w = 1.0 / cb + (WU[s] - WU[l]) + (WD[t] - WD[l]);
                if (c < -kEps && w < kBig / 2)
                    cand.push_back({c / w, (int)i, false});
            }
        }
        if (cand.empty()) return 0;
        std::sort(cand.begin(), cand.end(),
                  [](const Cand& a, const Cand& b) { return a.ratio < b.ratio; });

        std::vector<char> usedTree(N, 0);
        std::vector<int> path;
        std::vector<Arc> cyc;
        int applied = 0;
        for (const Cand& c : cand) {
            if (applied >= batch_) break;
            Arc e = tOffTree_[c.idx];
            // tree-edge disjointness (a tree edge = its child endpoint id)
            path.clear();
            bool disjoint = true;
            int x = g_.id(g_.target(e)), y = g_.id(g_.source(e));
            while (disjoint && tDepth_[x] > tDepth_[y]) {
                if (usedTree[x]) disjoint = false;
                else { path.push_back(x); x = tParent_[x]; }
            }
            while (disjoint && tDepth_[y] > tDepth_[x]) {
                if (usedTree[y]) disjoint = false;
                else { path.push_back(y); y = tParent_[y]; }
            }
            while (disjoint && x != y) {
                if (usedTree[x] || usedTree[y]) disjoint = false;
                else {
                    path.push_back(x); x = tParent_[x];
                    path.push_back(y); y = tParent_[y];
                }
            }
            if (!disjoint) continue;

            treeCycleArcs_(c.idx, c.fwd, cyc);
            // exact re-verification at the current residual capacities
            double cost = 0, delta = std::numeric_limits<double>::max();
            for (Arc a : cyc) {
                const int id = rg_.id(a);
                cost += rcost_[id];
                delta = std::min(delta, rcap_[id]);
            }
            if (cost >= -kEps || delta <= kEps) continue;
            for (int v : path) usedTree[v] = 1;
            for (Arc a : cyc) {
                const int id = rg_.id(a);
                rcap_[id] -= delta;
                rcap_[rrev_[id]] += delta;
                Arc oe = rorig_[a];
                flow_[oe] += rfwd_[a] ? delta : -delta;
            }
            ++cancellations;
            ++applied;
        }
        return applied;
    }
};
