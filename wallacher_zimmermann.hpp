#pragma once

/* wallacher_zimmermann.hpp

A combinatorial interior point method for the minimum cost flow problem,
implemented on top of the LEMON graph library, following

    C. Wallacher and U. Zimmermann,
    "A combinatorial interior point method for network flow problems",
    Mathematical Programming 56 (1992) 321-335.

The method is Gonzaga's potential reduction algorithm specialized to
networks.  Writing the bound-constrained problem

...    min c^T x   s.t.  Ax = b,  0 <= x <= u    ...               

in standard form with slacks z = (x, u - x), one minimizes the potential

...    f_alpha(z) = q log(c^T x - alpha) - sum_i log z_i,  q >= 4m,   ...

over strictly interior flows, where alpha <= alpha* is a lower bound on
the optimum.  The key combinatorial observation (Section 3) is that any
projected search direction corresponds to a conformal flow in the
residual graph G_x, and that it is enough to accept a single cycle
C of G_x that minimizes the ratio as search direction.

...    alpha(C) / beta(C)  =  a^T h / ||h||_1,                (Theorem 5.1) ... 

with the arc weights of eqs. (5.2), (5.3):

    forward  arc e:  alpha = (q/gap) c_e - 1/x_e + 1/(u_e - x_e)
    backward arc e:  alpha = -(q/gap) c_e + 1/x_e - 1/(u_e - x_e)
    both directions: beta  =            1/x_e + 1/(u_e - x_e)

One iteration of Algorithm 3.1 probes the negative-cycle oracle for the
parametric weights alpha - lambda*beta (each probe is a Bellman-Ford scan): 
a hit returns a cycle of ratio < lambda, a miss *certifies* that
every cycle has ratio >= lambda.  The first probe is at lambda = -1, the
threshold of Theorems 3.2/3.3:

   *** hit: descent schedule.  The cycle is sharpened by Dinkelbach steps and
    moved along with a line-searched step; by Theorem 3.2 this regime holds
    whenever alpha = alpha* and x is not optimal, and each cycle-step (one iteration)
    decreases the potential by at least 1/32 (Theorem 2.1).
   *** miss: update schedule.  Lawler bisection on [certLo, 0] tightens the
    certified bound certLo >= -1 on the min ratio, and the lower bound is
    pushed by Theorem 3.3 with the adaptive choice s = -certLo + eps,
        alpha := (1-s)/2 c^T x + (1+s)/2 alpha,            (eq. (3.11))
    multiplying the gap by (1+s)/2 -> close to 1/2 when the iterate is
    nearly centered.  (The paper fixes s = 1/2 only so that the plain
    nonpositive-cycle oracle of Section 5 suffices; the adaptive update
    is what lets Phase 2 converge in few iterations.)

Hence the gap c^T x - alpha shrinks below any tolerance in O(mL)
iterations, with Bellman-Ford negative cycle searches per iteration the
total bound is O(n m^2 L).

Phase 1 (Section 4): a strictly interior feasible starting flow is
produced by running the very same algorithm on the extended graph
G^e = (V u {v,w}, E^e), where every vertex imbalance of an arbitrary
interior point (here: midpoint x = u/2 is choosen) is routed through the
auxiliary vertices v, w, and only the arc (v,w) has cost 1.  The instance
is feasible iff the auxiliary optimum is 0, so alpha = 0 is the exact
lower bound of a feasible instance. Every Theorem-3.3 update therefore
certifies that the auxiliary optimum is >= alpha > 0, once that certified
bound (or the squeeze of the gap) passes the Phase-1 tolerance, the
instance is provably infeasible and this is the paper's "alpha is updated
during the algorithm" criterion made tolerance-robust.

Deviations from the idealized paper (documented engineering choices):
   * termination uses a gap tolerance instead of the bit-length bound
    2^{-L} (for integer data, gap <= 1 identifies the optimal basis).
   * nonzero lower bounds l <= x <= u are handled by shifting the problem
    internally to x' = x - l in [0, u - l] (the paper assumes l == 0).
   *** the line search minimizes the exact potential difference along the
    cycle by golden-section search, safeguarded by the explicit step of
    eq. (2.6) whose 1/32 descent is guaranteed by Theorem 2.1 so the
    search can never do worse than the theory.
   *** whenever a probe certifies a negative-cycle-free weight system, its
    converged Bellman-Ford potentials divided by q/gap yield LP dual
    potentials, and weak duality gives a lower bound that closes the gap
    directly near optimality (see dual_bound_).
   ** since every iterate is strictly interior, each arc always has both
    residual directions, so the incremental graph is built once with
    static topology; only its weights change between iterations.
   * after Phase 1 the auxiliary arcs carry a total flow <= the Phase-1
    tolerance, they are dropped, leaving conservation errors of that
    magnitude (the paper appeals to exact rounding at 2^{-L} instead).

how to use :
    WallacherZimmermann wz(g, lower, capacity, cost, supply);
    auto st = wz.solve();                       // Phase 1 + Phase 2
    if (st == WallacherZimmermann::Status::Optimal)
        std::cout << wz.get_flow_cost();

or running the two phases separately:
    if (wz.find_initial_interior_flow())        // Phase 1
        wz.run();                               // Phase 2

*/
#include <lemon/core.h>
#include <lemon/list_graph.h>
#include <lemon/path.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

// negative cycle oracle: Bellman-Ford-Moore FIFO with the BFCF
// ("follow path to the root") cycle check -> detects a cycle as soon as one
// closes in the predecessor graph instead of running all n rounds
#include "bfcf_negative_cycle.hpp"

class WallacherZimmermann {
public:
    using Graph = lemon::ListDigraph;
    using Node  = Graph::Node;
    using Arc   = Graph::Arc;

    enum class Status { OPTIMAL, Infeasible, IterationLimit };

    // number of potential-reduction iterations of the last phase that ran
    // With batched tree moves one iteration may move along up to k_batch_
    // cycles, so `cycle_steps` counts individual cycle steps, 
    // that is the unit comparable across algorithm variants.
    int iteration = 0;
    long long cycle_steps = 0;

    WallacherZimmermann(const Graph& g,
                        const Graph::ArcMap<double>& lower,
                        const Graph::ArcMap<double>& capacity,
                        const Graph::ArcMap<double>& cost,
                        const Graph::NodeMap<double>& supply)
        : g_(g), lower_(lower), capacity_(capacity), cost_(cost),
          supply_(supply), u_(g, 0.0), x_(g, 0.0), b_shift_(g, 0.0),
          rnode_(g), rorig_(rg_), rfwd_(rg_),
          rfwdArc_(g), rbwdArc_(g),
          ralpha_(rg_), rbeta_(rg_), rw_(rg_)
    {
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            b_shift_[v] = supply_[v];
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            u_[e] = capacity_[e] - lower_[e];
            cost_shift_ += cost_[e] * lower_[e];
            b_shift_[g_.source(e)] -= lower_[e];
            b_shift_[g_.target(e)] += lower_[e];
            if (u_[e] > 0) ++m_free_;
        }
        n_nodes_ = lemon::countNodes(g_);
        // Algorithm 3.1 uses q = 4m; every theorem only needs q >= 4m, and
        // the Theorem-3.3 update factor 2n(1+s)/q strengthens with larger q
        // while the barrier gets relatively cheaper.  q = 8m
        // was measured to need noticeably fewer iterations; beyond that the
        // per-cycle residual capacities become the binding constraint.
        q_ = 8.0 * m_free_;
    }

    // tuning parameters all option 
    WallacherZimmermann& tolerance(double t)       { tol_ = t;      return *this; }
    WallacherZimmermann& phase1Tolerance(double t) { p1tol_ = t;    return *this; }
    WallacherZimmermann& max_iterations(int k)      { max_iter_ = k;  return *this; }
    WallacherZimmermann& verbose(bool b)           { verbose_ = b;  return *this; }
    WallacherZimmermann& tree_routing(bool b)       { tree_seed_ = b; return *this; }

    // flow access 
    void   set_flow(Arc e, double f) { x_[e] = f - lower_[e]; }
    double flow(Arc e) const        { return x_[e] + lower_[e]; }

    double get_flow_cost() const {
        double total = 0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            total += cost_[e] * flow(e);
        return total;
    }

    // running routines 

    Status solve() {
        if (!find_initial_interior_flow()) return Status::Infeasible;
        return run();
    }

    /* 
    single-phase big-M solve (suggested by L. Vegh) 
    Instead of the paper's two phases: seed a strictly interior flow on
    the real arcs, add one artificial node z with demand 0, and route each
    vertex excess/deficit over an artificial arc (v,z) with respect to (z,v) with a
    large cost M. One run of the potential reduction then drains the
    artificial arcs and optimizes the real flow simultaneously, the
    crossover finishes on an exact vertex where the artificial arcs carry
    exactly 0.  Infeasibility shows up as artificial flow surviving in the
    optimum.
    */

    Status solve_single_phase() {
        iteration = 0;

        double bsum = 0, babs = 0;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            bsum += supply_[v];
            babs += std::fabs(supply_[v]);
        }
        if (std::fabs(bsum) > 1e-9 * (1.0 + babs)) return Status::Infeasible;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] < 0) return Status::Infeasible;

        seed_interior_();
        Graph::NodeMap<double> excess(g_, 0.0);
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            excess[v] = b_shift_[v];
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            excess[g_.source(e)] -= x_[e];
            excess[g_.target(e)] += x_[e];
        }
        if (tree_seed_) tree_reduce_(excess);

        const double excEps = 1e-9;
        double cmax0 = 1, Ucap = 1;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0) {
                cmax0 = std::max(cmax0, std::fabs(cost_[e]));
                Ucap += u_[e];
            }
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            Ucap += std::fabs(b_shift_[v]);
        const double M = 1.0 + double(n_nodes_) * cmax0;

        // extended graph: real arcs + artificial star through z
        Graph ge;
        Graph::ArcMap<double> glo(ge), gup(ge), gco(ge), gx(ge);
        Graph::NodeMap<double> gb(ge);
        std::vector<std::pair<Arc, Arc>> link;         // (ge arc, g arc)
        std::vector<Arc> artificial;                   // ge arcs
        Graph::NodeMap<Node> mirror(g_);

        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            Node nv = ge.addNode(); mirror[v] = nv; gb[nv] = b_shift_[v];
        }
        Node z = ge.addNode(); gb[z] = 0;

        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) continue;
            Arc a = ge.addArc(mirror[g_.source(e)], mirror[g_.target(e)]);
            glo[a] = 0; gup[a] = u_[e]; gco[a] = cost_[e]; gx[a] = x_[e];
            link.emplace_back(a, e);
        }
        double surplus = 0;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            // tight artificial capacities: the arc only ever drains, and a
            // narrow interval keeps its barrier and dual contributions harmless
            if (excess[v] > excEps) {
                Arc a = ge.addArc(mirror[v], z);
                glo[a] = 0; gup[a] = 2.0 * excess[v] + 1.0;
                gco[a] = M; gx[a] = excess[v];
                artificial.push_back(a);
                surplus += excess[v];
            } else if (excess[v] < -excEps) {
                Arc a = ge.addArc(z, mirror[v]);
                glo[a] = 0; gup[a] = -2.0 * excess[v] + 1.0;
                gco[a] = M; gx[a] = -excess[v];
                artificial.push_back(a);
            }
        }
        if (artificial.empty()) return run_shifted_(initial_bound_());
        (void)Ucap;

        WallacherZimmermann aux(ge, glo, gup, gco, gb);
        aux.tol_ = tol_;  aux.max_iter_ = max_iter_;  aux.verbose_ = verbose_;
        aux.art_cost_ = M - 0.5;
        for (Graph::ArcIt a(ge); a != lemon::INVALID; ++a) aux.x_[a] = gx[a];
        aux.build_residual_();
        Status st = aux.iterate_(aux.initial_bound_(), /*phase1=*/false, 0.0);
        iteration = aux.iteration;
        cycle_steps = aux.cycle_steps;
        if (st != Status::OPTIMAL) return st; 

        double artFlow = 0;
        for (Arc a : artificial) artFlow += aux.x_[a];
        if (artFlow > 1e-6 * (1.0 + surplus)) return Status::Infeasible;

        for (const auto& pr : link) x_[pr.second] = aux.x_[pr.first];
        return Status::OPTIMAL;
    }

    // Phase 2 with the computable initial lower bound
    //     alpha_0 = -1 + sum_e min(0, c_e) u_e  <=  min{c^T x | 0 <= x <= u},
    // valid because relaxing conservation only enlarges the feasible set.
    // Requires a strictly interior feasible flow (Phase 1 provides one).
    Status run() { return run_shifted_(initial_bound_()); }

    // Phase 2 with a user-supplied lower bound on the true optimal cost.
    Status run(double alphaTrue) { return run_shifted_(alphaTrue - cost_shift_); }

    // Phase 1 (Section 4).  Returns true and leaves a strictly interior,
    // feasible flow in place, or returns false if the instance is infeasible
    // or the auxiliary run hit its iteration limit.
    bool find_initial_interior_flow() {
        iteration = 0;

        // necessary condition (4.1): total supply must be zero, and l <= u
        double bsum = 0, babs = 0;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            bsum += supply_[v];
            babs += std::fabs(supply_[v]);
        }
        if (std::fabs(bsum) > 1e-9 * (1.0 + babs)) return false;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] < 0) return false;

        // supplies of the shifted problem (LEMON convention: out - in = b)
        const Graph::NodeMap<double>& b = b_shift_;

        // any strictly interior point does (Section 4)
        seed_interior_();

        // excess_i = b_i + inflow - outflow, zero everywhere <=> feasible
        Graph::NodeMap<double> excess(g_, 0.0);
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) excess[v] = b[v];
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            excess[g_.source(e)] -= x_[e];
            excess[g_.target(e)] += x_[e];
        }
        if (tree_seed_) tree_reduce_(excess);

        const double excEps = 1e-9;
        double surplus = 0, Ucap = 1;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            surplus += std::max(excess[v], 0.0);
            Ucap += std::fabs(b[v]);
        }
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0) Ucap += u_[e];
        if (surplus <= excEps) return true;       // midpoint already feasible

        // extended graph G^e = (V u {v,w}, E^e) of Section 4 
        // note: LEMON maps only apply their constructor default to items
        // that already exist, so the ge -> g correspondence is kept in an
        // explicit pair list instead of an ArcMap<Arc>.
        Graph ge;
        Graph::ArcMap<double> glo(ge), gup(ge), gco(ge), gx(ge);
        Graph::NodeMap<double> gb(ge);
        std::vector<std::pair<Arc, Arc>> link;           // (ge arc, g arc)
        Graph::NodeMap<Node> mirror(g_);

        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            Node nv = ge.addNode();
            mirror[v] = nv;
            gb[nv] = b[v];
        }
        Node vplus  = ge.addNode(); gb[vplus]  = 0;
        Node wminus = ge.addNode(); gb[wminus] = 0;

        // (v,w) is the only arc with nonzero cost, its flow is the objective.
        // Tight capacities on the auxiliary arcs:
        // wide intervals make their barrier terms meaningless and blow up the
        // boundary clamp, whose size scales with the capacity.
        Arc evw = ge.addArc(vplus, wminus);
        glo[evw] = 0; gup[evw] = 2.0 * surplus + 1.0; gco[evw] = 1;
        gx[evw] = surplus;
        (void)Ucap;

        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) continue;
            Arc a = ge.addArc(mirror[g_.source(e)], mirror[g_.target(e)]);
            glo[a] = 0; gup[a] = u_[e]; gco[a] = 0; gx[a] = x_[e];
            link.emplace_back(a, e);
        }
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            if (excess[v] > excEps) {
                Arc a = ge.addArc(mirror[v], vplus);
                glo[a] = 0; gup[a] = 2.0 * excess[v] + 1.0;
                gco[a] = 0; gx[a] = excess[v];
            } else if (excess[v] < -excEps) {
                Arc a = ge.addArc(wminus, mirror[v]);
                glo[a] = 0; gup[a] = -2.0 * excess[v] + 1.0;
                gco[a] = 0; gx[a] = -excess[v];
            }
        }

        // run the algorithm on G^e starting from the exact bound alpha = 0:
        // the instance is feasible  <=>  the auxiliary optimum is 0.
        // The tolerance is relative to the initial imbalance (an absolute
        // one makes the tail linear in the number of imbalanced vertices),
        // but it must also be cost-aware: the conservation slack left by
        // dropping the auxiliary arcs perturbs the achievable cost by up to
        // slack * cmax, so p1stop > tol/(cmax+1) can let Phase 2 "converge"
        // to a slack-corrupted cost below the true optimum (observed on a
        // dense GOTO instance with costs up to 1e6).  The tail stays cheap
        // because every visit to an auxiliary arc shrinks its flow by the
        // interior fraction (x1e-5), so 5 more orders of tolerance cost
        // only ~one extra visit per remaining auxiliary arc.
        double cmax0 = 1.0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0) cmax0 = std::max(cmax0, std::fabs(cost_[e]));
        double p1stop = std::min(std::max(p1tol_, 1e-7 * surplus),
                                 tol_ / (4.0 * (cmax0 + 1.0)));
        p1stop = std::max(p1stop, 1e-14 * surplus + 1e-14);
        WallacherZimmermann aux(ge, glo, gup, gco, gb);
        aux.tol_ = tol_;   aux.p1tol_ = p1tol_;  aux.max_iter_ = max_iter_;
        aux.verbose_ = verbose_;
        for (Graph::ArcIt a(ge); a != lemon::INVALID; ++a) aux.x_[a] = gx[a];
        aux.build_residual_();
        Status st = aux.iterate_(0.0, /*phase1=*/true, p1stop);
        iteration = aux.iteration;
        cycle_steps = aux.cycle_steps;
        if (st != Status::OPTIMAL) return false; 

        // keep the original arcs, drop the now nearly empty auxiliary ones
        for (const auto& pr : link) x_[pr.second] = aux.x_[pr.first];
        return true;
    }

private:
    // problem data 
    const Graph& g_;
    const Graph::ArcMap<double>&  lower_;
    const Graph::ArcMap<double>&  capacity_;
    const Graph::ArcMap<double>&  cost_;
    const Graph::NodeMap<double>& supply_;

    // internally the problem is shifted to zero lower bounds (as the paper assumes):
    // x_ = flow - lower  must stay in the open hyperrectangle (0, u_)
    Graph::ArcMap<double> u_;                 // capacity - lower
    Graph::ArcMap<double> x_;                 // current interior flow
    Graph::NodeMap<double> b_shift_;           // supplies of the shifted problem
    double cost_shift_ = 0;                    // c^T l
    int    n_nodes_ = 0;
    int    m_free_  = 0;                       // arcs with u_ > 0 ("m")
    double q_      = 0;                       // potential weight q = 8m

    // Residual graph G_x (Section 3) 
    // strictly interior iterates always admit both residual directions, so
    // the topology is static, only the weights are refreshed per iteration
    Graph rg_;
    std::vector<Node> rroots_;                // all rg nodes, listed once
    Graph::NodeMap<Node>  rnode_;             // g node -> rg node
    Graph::ArcMap<Arc>    rorig_;             // rg arc -> g arc
    Graph::ArcMap<bool>   rfwd_;              // forward or backward copy
    Graph::ArcMap<Arc>    rfwdArc_;           // g arc -> forward rg arc
    Graph::ArcMap<Arc>    rbwdArc_;           // g arc -> backward rg arc
    Graph::ArcMap<double> ralpha_;            // alpha_i of eq. (5.2)
    Graph::ArcMap<double> rbeta_;             // beta_i  of eq. (5.3)
    Graph::ArcMap<double> rw_;                // parametric alpha - lambda*beta

    // spanning-tree oracle state (CKLPPS Sec. 4.2 warm-up heuristic)
    std::vector<Arc>  tParentArc_;            // per node id: arc to parent
    std::vector<int>  tParentUp_;             // 1 if that arc points to parent
    std::vector<int>  tDepth_;
    std::vector<int>  tParent_;               // parent node id (-1 = root)
    std::vector<Node> tOrder_;                // parents before children
    std::vector<Arc>  tOffTree_;              // non-tree free arcs
    std::vector<int>  tOffLca_;               // their LCAs (topology-only,
                                              // computed once per rebuild)
    int  tree_age_ = 1 << 30;                  // iterations since last build
    int  k_batch_  = 16;                       // max tree moves per iteration

    // parameters 
    double tol_     = 1.0;                    // Phase-2 stop: gap <= tol_
    double p1tol_   = 1e-6;                   // Phase-1 stop: aux cost <= p1tol_
    int    max_iter_ = 50000;
    bool   verbose_ = false;
    bool   tree_seed_ = false;                 // tree-route seed imbalances
    // arcs with cost >= art_cost_ are big-M artificial arcs of the single-
    // phase transformation: they are skipped when Bellman-Ford labels are
    // computed for dual potentials (their M-scale weights would wreck every
    // label they touch), but participate fully in the optimization itself
    double art_cost_ = std::numeric_limits<double>::infinity();
    // worst conservation violation of the Phase-2 starting flow (the
    // Phase-1 tolerance slack); while it is material, gap-based optimality
    // is not trustworthy the slack-violating interior cost can undercut
    // the true optimum, so acceptance requires a crossover-repaired vertex
    double slack_s_ = 0;
    double cmax_   = 1;                       // max |cost|, for the slack test
    int    slack_defer_ = 0;
    static constexpr double k_interior = 0.99999;  // to never touch the boundary


    double initial_bound_() const {
        double alpha0 = -1.0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0) alpha0 += std::min(0.0, cost_[e]) * u_[e];
        return alpha0;
    }

    // strictly interior start point, biased by cost: seeding expensive arcs
    // low starts the cost descent from a much cheaper c^T x
    void seed_interior_() {
        double cbar = 0; int npos = 0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0 && cost_[e] > 0) { cbar += cost_[e]; ++npos; }
        cbar = (npos > 0) ? cbar / npos : 1.0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) { x_[e] = 0.0; continue; }
            const double rel = std::max(0.0, cost_[e]) / cbar;
            x_[e] = u_[e] * (0.02 + 0.48 / (1.0 + rel * rel));
        }
    }

    // push the seed imbalances toward BFS-tree roots, staying safely inside
    // each interval (2%..98%).  This concentrates and largely cancels the vertex
    // excesses, so far fewer and much lighter artificial arcs are needed
    // the potential reduction then wastes fewer iterations draining them.
    void tree_reduce_(Graph::NodeMap<double>& excess) {
        const int N = g_.maxNodeId() + 1;
        std::vector<char> vis(N, 0);
        std::vector<Node> order; order.reserve(N);
        std::vector<Arc>  parentArc(N, lemon::INVALID);
        std::vector<Node> parentNode(N, lemon::INVALID);
        for (Graph::NodeIt r(g_); r != lemon::INVALID; ++r) {
            if (vis[g_.id(r)]) continue;
            std::deque<Node> bfs{r};
            vis[g_.id(r)] = 1;
            while (!bfs.empty()) {
                Node v = bfs.front(); bfs.pop_front();
                order.push_back(v);
                for (Graph::OutArcIt e(g_, v); e != lemon::INVALID; ++e) {
                    Node w = g_.target(e);
                    if (u_[e] > 0 && !vis[g_.id(w)]) {
                        vis[g_.id(w)] = 1;
                        parentArc[g_.id(w)] = e; parentNode[g_.id(w)] = v;
                        bfs.push_back(w);
                    }
                }
                for (Graph::InArcIt e(g_, v); e != lemon::INVALID; ++e) {
                    Node w = g_.source(e);
                    if (u_[e] > 0 && !vis[g_.id(w)]) {
                        vis[g_.id(w)] = 1;
                        parentArc[g_.id(w)] = e; parentNode[g_.id(w)] = v;
                        bfs.push_back(w);
                    }
                }
            }
        }
        // children before parents: each node forwards what it can
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            Node v = *it;
            const int id = g_.id(v);
            if (parentArc[id] == lemon::INVALID) continue;   // root
            Arc e = parentArc[id];
            const double lo = 0.02 * u_[e], hi = 0.98 * u_[e];
            double dx = (g_.source(e) == v) ? excess[v] : -excess[v];
            dx = std::min(std::max(dx, lo - x_[e]), hi - x_[e]);
            x_[e] += dx;
            const double moved = (g_.source(e) == v) ? dx : -dx;
            excess[v] -= moved;
            excess[parentNode[id]] += moved;
        }
    }

    Status run_shifted_(double alphaS) {
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0 && !(x_[e] > 0 && x_[e] < u_[e])) {
                std::cerr << "WallacherZimmermann: flow is not strictly "
                             "interior; call find_initial_interior_flow() "
                             "first\n";
                return Status::Infeasible;
            }
        // record the conservation slack the starting flow carries (Phase-1
        // tolerance residue) and the cost scale it must be weighed against
        slack_s_ = 0;
        cmax_ = 1;
        {
            Graph::NodeMap<double> ex(g_, 0.0);
            for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
                ex[v] = b_shift_[v];
            for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
                ex[g_.source(e)] -= x_[e];
                ex[g_.target(e)] += x_[e];
                cmax_ = std::max(cmax_, std::fabs(cost_[e]));
            }
            for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
                slack_s_ = std::max(slack_s_, std::fabs(ex[v]));
        }
        build_residual_();
        return iterate_(alphaS, /*phase1=*/false, 0.0);
    }

    void build_residual_() {
        rg_.clear();
        rroots_.clear();
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
            rnode_[v] = rg_.addNode();
            rroots_.push_back(rnode_[v]);
        }
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) continue;
            Arc f = rg_.addArc(rnode_[g_.source(e)], rnode_[g_.target(e)]);
            rorig_[f] = e;  rfwd_[f] = true;
            Arc r = rg_.addArc(rnode_[g_.target(e)], rnode_[g_.source(e)]);
            rorig_[r] = e;  rfwd_[r] = false;
            rfwdArc_[e] = f;  rbwdArc_[e] = r;
        }
        tree_age_ = 1 << 30;
    }

    //  spanning-tree fundamental-cycle oracle 
    // The static warm-up of CKLPPS Sec. 4.2: on a low-stretch spanning tree
    // (approximated by the minimum spanning tree w.r.t. the current lengths
    // beta), the best fundamental cycle of an off-tree arc is an O~(1)-
    // approximate undirected min-ratio cycle.  Our gradient alpha is exactly
    // antisymmetric, so root-path prefix sums evaluate every off-tree arc's
    // cycle in O(1) gradient work plus one depth-walk LCA for the length.
    // Cost: O(m log m) per (periodic) tree rebuild, O(m * depth) per query 
    // no Bellman-Ford probes at all.

    void build_tree_() {
        const int N = g_.maxNodeId() + 1;
        std::vector<Arc> arcs;
        arcs.reserve(m_free_);
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            if (u_[e] > 0) arcs.push_back(e);
        std::sort(arcs.begin(), arcs.end(), [&](Arc a, Arc b) {
            return rbeta_[rfwdArc_[a]] < rbeta_[rfwdArc_[b]];
        });

        std::vector<int> uf(N);
        for (int i = 0; i < N; ++i) uf[i] = i;
        std::function<int(int)> find = [&](int v) {
            while (uf[v] != v) { uf[v] = uf[uf[v]]; v = uf[v]; }
            return v;
        };

        std::vector<std::vector<std::pair<Node, Arc>>> adj(N);
        tOffTree_.clear();
        for (Arc e : arcs) {
            const int a = g_.id(g_.source(e)), b = g_.id(g_.target(e));
            const int ra = find(a), rb = find(b);
            if (ra == rb) { tOffTree_.push_back(e); continue; }
            uf[ra] = rb;
            adj[a].push_back({g_.target(e), e});
            adj[b].push_back({g_.source(e), e});
        }

        tParentArc_.assign(N, lemon::INVALID);
        tParentUp_.assign(N, 0);
        tDepth_.assign(N, 0);
        tParent_.assign(N, -1);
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
        // LCAs of the off-tree arcs: pure topology, so pay the depth walks
        // once per rebuild and make every per-iteration query O(1)
        tOffLca_.assign(tOffTree_.size(), -1);
        for (size_t i = 0; i < tOffTree_.size(); ++i) {
            int x = g_.id(g_.source(tOffTree_[i]));
            int y = g_.id(g_.target(tOffTree_[i]));
            while (tDepth_[x] > tDepth_[y]) x = tParent_[x];
            while (tDepth_[y] > tDepth_[x]) y = tParent_[y];
            while (x != y) { x = tParent_[x]; y = tParent_[y]; }
            tOffLca_[i] = x;
        }
        tree_age_ = 0;
    }

    // reconstruct the fundamental cycle of off-tree arc `oa` as residual
    // arcs, if the gradient favours traversing it backwards (fwd == false),
    // every arc of the cycle flips
    void treeCycleArcs_(Arc oa, bool fwd, std::vector<Arc>& cyc) const {
        cyc.clear();
        cyc.push_back(fwd ? rfwdArc_[oa] : rbwdArc_[oa]);
        auto push = [&](int v, bool towardParent) {
            // arc between v and parent, traversed toward parent iff
            // towardParent; select the residual copy matching the traversal
            Arc e = tParentArc_[v];
            const bool along = (tParentUp_[v] != 0) == towardParent;
            cyc.push_back((along == fwd) ? rfwdArc_[e] : rbwdArc_[e]);
        };
        int x = g_.id(g_.target(oa)), y = g_.id(g_.source(oa));
        while (tDepth_[x] > tDepth_[y]) { push(x, true);  x = tParent_[x]; }
        while (tDepth_[y] > tDepth_[x]) { push(y, false); y = tParent_[y]; }
        while (x != y) {
            push(x, true);  x = tParent_[x];
            push(y, false); y = tParent_[y];
        }
    }

    // batched steps along arc-disjoint fundamental cycles: one tree
    // scan (one set of prefix sums) is amortized over up to k_batch_ moves.
    // Disjointness keeps the selected cycles' alpha/beta entries untouched
    // by each other's moves, and every move is still individually verified
    // against the exact potential at the current gap, so correctness never
    // rests on the slightly stale selection ranking.  Returns #moves.
    int treeBatchMoves_(double alphaS, double& cS) {
        // rebuild period swept on two instances: 4 pays too much rebuild
        // cost, 64 lets the tree go stale (direction quality collapses);
        // 8..32 are equivalent within noise, 32 is cheapest
        if (tree_age_ >= 32) build_tree_();
        ++tree_age_;

        const int N = g_.maxNodeId() + 1;
        std::vector<double> gUp(N, 0.0), lUp(N, 0.0);
        for (Node v : tOrder_) {
            const int id = g_.id(v);
            const int p = tParent_[id];
            if (p < 0) continue;
            Arc e = tParentArc_[id];
            const double af = ralpha_[rfwdArc_[e]];
            gUp[id] = gUp[p] + (tParentUp_[id] ? af : -af);
            lUp[id] = lUp[p] + rbeta_[rfwdArc_[e]];
        }

        struct Cand { double ratio; double val; int idx; };
        std::vector<Cand> cand;
        for (size_t i = 0; i < tOffTree_.size(); ++i) {
            Arc e = tOffTree_[i];
            const int a = g_.id(g_.source(e)), b = g_.id(g_.target(e));
            // gradient of the cycle "e forward, then tree path b -> a"
            const double val = ralpha_[rfwdArc_[e]] + gUp[b] - gUp[a];
            const double len = rbeta_[rfwdArc_[e]] +
                               lUp[a] + lUp[b] - 2.0 * lUp[tOffLca_[i]];
            const double ratio = -std::fabs(val) / len;   // best orientation
            if (ratio <= -1.0) cand.push_back({ratio, val, (int)i});
        }
        if (cand.empty()) return 0;
        std::sort(cand.begin(), cand.end(),
                  [](const Cand& a, const Cand& b) { return a.ratio < b.ratio; });

        // greedy arc-disjoint selection, a tree arc is identified by the id
        // of its child endpoint
        std::vector<char> usedTree(N, 0);
        std::vector<int> path;
        std::vector<Arc> cyc;
        int applied = 0;
        for (const Cand& c : cand) {
            if (applied >= k_batch_) break;
            Arc e = tOffTree_[c.idx];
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
            for (int v : path) usedTree[v] = 1;

            treeCycleArcs_(e, c.val < 0, cyc);
            const double gap = cS - alphaS;
            if (gap <= 0) break;
            CycleData d = cycleData_(cyc, gap);
            if (d.alphaC >= 0) continue;               // stale ranking: skip
            const double lam = lineSearch_(cyc, d, gap);
            if (lam <= 0) continue;
            for (Arc a : cyc) {
                Arc oe = rorig_[a];
                x_[oe] += rfwd_[a] ? lam : -lam;
                // rounding guard only: each clamp perturbs conservation by
                // its size, so it must stay at true floating-point scale
                // (1e-12 * u on a 1e9-capacity arc silently injected 1e-3
                // of slack per touch -- measured)
                const double eps = 1e-15 * std::max(1.0, u_[oe]);
                x_[oe] = std::min(std::max(x_[oe], eps), u_[oe] - eps);
            }
            cS += lam * d.costC;                       // incremental c^T x
            ++applied;
            ++cycle_steps;
        }
        return applied;
    }

    // arc weights of eqs. (5.2), (5.3); gap = c^T x - alpha
    void compute_weights_(double gap) {
        const double scale = q_ / gap;
        for (Graph::ArcIt a(rg_); a != lemon::INVALID; ++a) {
            Arc e = rorig_[a];
            const double ix = 1.0 / x_[e];
            const double iy = 1.0 / (u_[e] - x_[e]);
            rbeta_[a]  = ix + iy;
            ralpha_[a] = rfwd_[a] ?  scale * cost_[e] - ix + iy
                                  : -scale * cost_[e] + ix - iy;
        }
    }

    void set_parametric_weights_(double lambda) {
        for (Graph::ArcIt a(rg_); a != lemon::INVALID; ++a)
            rw_[a] = ralpha_[a] - lambda * rbeta_[a];
    }

    // lazy view of alpha - lambda*beta: probes touch only the arcs the
    // negative-cycle search actually scans, instead of materializing the
    // full weight map on every probe (measured ~40% of total runtime)
    struct ParamWeight {
        typedef double Value;
        const Graph::ArcMap<double>* a;
        const Graph::ArcMap<double>* b;
        double lambda;
        double operator[](Arc e) const { return (*a)[e] - lambda * (*b)[e]; }
    };

    // negative cycle w.r.t. lazy weights alpha - lambda*beta, delegated to
    // the BFCF detector (multi-source from all residual nodes, the root list
    // is prepared once in build_residual_ and reused across all calls)
    bool negativeCycleAt_(double lambda, std::vector<Arc>& cyc) const {
        ParamWeight w{&ralpha_, &rbeta_, lambda};
        long long scans = 0;
        lemon::Path<Graph> path;
        if (!bfcfNegativeCycleRooted(rg_, w, rroots_, &scans, &path))
            return false;
        cyc.clear();
        for (lemon::Path<Graph>::ArcIt a(path); a != lemon::INVALID; ++a)
            cyc.push_back(a);
        return true;
    }

    // Step 2 of Algorithm 3.1: a (near-)minimum-ratio cycle
    //     lambda* = min { alpha(C)/beta(C) | C cycle in G_x }   (Theorem 5.1)
    // via the negative-cycle oracle.  One probe at lambda answers exactly:
    // a hit returns a cycle of ratio < lambda, a miss certifies that every
    // cycle has ratio >= lambda  only misses are certificates!  (A first-
    // found cycle whose ratio barely improves the previous one proves
    // nothing: the oracle stops at the first cycle that closes, which may be
    // far from optimal.)
    //
    // The probes are organized around the threshold -1 of Theorems 3.2/3.3:
    //   * hit at -1  (descent regime, alpha < alpha* or x not optimal):
    //     no bound update is possible anyway, so no certificate is needed 
    //     the cycle is sharpened by plain Dinkelbach steps and returned,
    //   * miss at -1 (update regime): min ratio >= -1 is certified; bisect
    //     a la Lawler on [certLo, hi]: every miss raises the certified bound
    //     (strengthening the Theorem-3.3 update), every hit sharpens the
    //     cycle.  A handful of probes suffices for a 2%-tight certificate.
    struct RatioCycle {
        std::vector<Arc> arcs;    // best cycle found (may be empty)
        double ratio = 0;         // its alpha(C)/beta(C)
        double certLo =           // certified lower bound on the min ratio
            -std::numeric_limits<double>::infinity();
    };

    bool probe_(double lambda, std::vector<Arc>& cur) {
        return negativeCycleAt_(lambda, cur);
    }

    // Weak-duality bound.  For any node potentials p,
    //     LB(p) = sum_v b'_v p_v + sum_e u_e min(0, c_e - p_src + p_dst)
    // is a valid lower bound on min{c^T x' | Ax' = b', 0 <= x' <= u'}.
    // When the parametric weights alpha - lambda*beta admit no negative
    // cycle (certified by the call), their converged Bellman-Ford labels
    // pi satisfy w_a + pi_src - pi_dst >= 0; since w = (q/gap)(+-c) +
    // barrier terms, p := -pi/scale approximates optimal LP potentials and
    // the bound becomes tight as the iterate approaches optimality.  This
    // closes the duality gap directly instead of waiting for the geometric
    // alpha updates, whose factor -> 1 is useless near ratio -1.

    // capped SPFA on rw_, labels are usable no matter what (weak duality
    // holds for any potentials), the cap only limits their quality when the
    // weights still admit negative cycles
    void spfaLabels_(Graph::NodeMap<double>& dist) const {
        Graph::NodeMap<bool> inq(rg_, true);
        std::deque<Node> queue(rroots_.begin(), rroots_.end());
        long long pops = 0;
        const long long popCap = 60LL * (long long)rroots_.size() + 100000;
        while (!queue.empty() && ++pops <= popCap) {
            Node s = queue.front();
            queue.pop_front();
            inq[s] = false;
            for (Graph::OutArcIt a(rg_, s); a != lemon::INVALID; ++a) {
                if (cost_[rorig_[a]] >= art_cost_) continue;   // big-M arc
                Node t = rg_.target(a);
                const double dt = dist[s] + rw_[a];
                if (dt < dist[t] - 1e-12) {
                    dist[t] = dt;
                    if (!inq[t]) { inq[t] = true; queue.push_back(t); }
                }
            }
        }
    }

    double lbFrom_(const Graph::NodeMap<double>& p) const {
        double lb = 0;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            lb += b_shift_[v] * p[v];
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) continue;
            const double cp = cost_[e] - p[g_.source(e)] + p[g_.target(e)];
            if (cp < 0) lb += u_[e] * cp;
        }
        return lb;
    }

    // potentials from the certified cycle-free parametric weights
    double dual_bound_(double lambda, double gap, Graph::NodeMap<double>& p) {
        set_parametric_weights_(lambda);
        Graph::NodeMap<double> dist(rg_, 0.0);
        spfaLabels_(dist);
        const double scale = q_ / gap;
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            p[v] = -dist[rnode_[v]] / scale;
        return lbFrom_(p);
    }

    // potentials from the pure residual costs (no barrier noise), labels are
    // rough while cost-negative cycles abound, but sharpen exactly when the
    // iterate approaches optimality which is when they are needed
    double cost_dual_bound_(Graph::NodeMap<double>& p) {
        for (Graph::ArcIt a(rg_); a != lemon::INVALID; ++a)
            rw_[a] = rfwd_[a] ? cost_[rorig_[a]] : -cost_[rorig_[a]];
        Graph::NodeMap<double> dist(rg_, 0.0);
        spfaLabels_(dist);
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            p[v] = -dist[rnode_[v]];
        return lbFrom_(p);
    }

    // crossover to an optimal vertex (complementary slackness) :
    // At an optimum, arcs with positive reduced cost sit at 0 and arcs with
    // negative reduced cost at u. fix every arc whose |reduced cost| clears
    // a threshold, route the resulting vertex imbalances through the
    // remaining near-zero arcs by a plain BFS max-flow, and accept the
    // vertex iff its cost provably lies within tol_ of the lower bound.
    // This implements the rounding the paper delegates to "accept x with
    // c^T x - alpha <= 2^-L": it jumps from a merely near-optimal interior
    // point straight to the optimal vertex.

    struct EkArc { int to; double cap; int rev; int gid; };

    // route the vertex imbalances left by the classification through the
    // free arcs.  Max-flow by Dinic's algorithm (BFS level graph + blocking
    // flow): a hand-rolled Edmonds-Karp with a bounded augmentation count
    // silently declared feasible systems "infeasible" on dense instances
    // with large capacities, which starved the crossover of candidates and
    // let a Phase-1-slack-corrupted cost through (measured on a dense GOTO
    // instance).  LEMON's Preflow would do, but including its header
    // triggers the toolchain linker bug, so Dinic is
    // implemented locally with an iterative DFS.
    bool feasCompletion_(const std::vector<int>& cls, Graph::ArcMap<double>& xNew) {
        const int N = g_.maxNodeId() + 1, S = N, T = N + 1, V = N + 2;
        std::vector<std::vector<EkArc>> adj(V);
        auto addEdge = [&](int a, int b, double cap, int gid) {
            adj[a].push_back({b, cap, (int)adj[b].size(), gid});
            adj[b].push_back({a, 0.0, (int)adj[a].size() - 1, -1});
        };

        // net out-flow the free arcs must provide at each vertex
        std::vector<double> d(N, 0.0);
        for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v)
            d[g_.id(v)] = b_shift_[v];
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
            if (u_[e] <= 0) continue;
            const int id = g_.id(e);
            if (cls[id] == 2) {                       // fixed at capacity
                d[g_.id(g_.source(e))] -= u_[e];
                d[g_.id(g_.target(e))] += u_[e];
            } else if (cls[id] == 0) {                // free
                addEdge(g_.id(g_.source(e)), g_.id(g_.target(e)), u_[e], id);
            }
        }
        double need = 0;
        for (int v = 0; v < N; ++v) {
            if (d[v] > 0) { addEdge(S, v, d[v], -1); need += d[v]; }
            else if (d[v] < 0) addEdge(v, T, -d[v], -1);
        }

        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            xNew[e] = (u_[e] > 0 && cls[g_.id(e)] == 2) ? u_[e] : 0.0;
        if (need <= 0) return true;

        const double feps = 1e-12;
        std::vector<int> level(V), it(V);
        auto bfs = [&]() {
            std::fill(level.begin(), level.end(), -1);
            std::deque<int> q{S};
            level[S] = 0;
            while (!q.empty()) {
                int v = q.front(); q.pop_front();
                for (const EkArc& a : adj[v])
                    if (a.cap > feps && level[a.to] < 0) {
                        level[a.to] = level[v] + 1;
                        q.push_back(a.to);
                    }
            }
            return level[T] >= 0;
        };

        double flow = 0;
        std::vector<int> pathV, pathE;
        while (flow < need - 1e-7 * (1.0 + need) && bfs()) {
            std::fill(it.begin(), it.end(), 0);
            pathV.assign(1, S);
            pathE.clear();
            while (!pathV.empty()) {
                int v = pathV.back();
                if (v == T) {
                    double push = std::numeric_limits<double>::max();
                    for (size_t k = 0; k < pathE.size(); ++k)
                        push = std::min(push, adj[pathV[k]][pathE[k]].cap);
                    for (size_t k = 0; k < pathE.size(); ++k) {
                        EkArc& a = adj[pathV[k]][pathE[k]];
                        a.cap -= push;
                        adj[a.to][a.rev].cap += push;
                    }
                    flow += push;
                    // retreat to the first saturated edge of the path
                    size_t k = 0;
                    while (k < pathE.size() &&
                           adj[pathV[k]][pathE[k]].cap > feps) ++k;
                    pathV.resize(k + 1);
                    pathE.resize(k);
                    continue;
                }
                bool advanced = false;
                for (int& i = it[v]; i < (int)adj[v].size(); ++i) {
                    EkArc& a = adj[v][i];
                    if (a.cap > feps && level[a.to] == level[v] + 1) {
                        pathV.push_back(a.to);
                        pathE.push_back(i);
                        advanced = true;
                        break;
                    }
                }
                if (!advanced) {
                    level[v] = -1;                    // dead end
                    pathV.pop_back();
                    if (!pathE.empty()) pathE.pop_back();
                }
            }
        }
        if (flow < need - 1e-7 * (1.0 + need)) return false;

        for (int v = 0; v < V; ++v)
            for (const EkArc& a : adj[v])
                if (a.gid >= 0)                        // used free capacity
                    xNew[g_.arcFromId(a.gid)] = adj[a.to][a.rev].cap;
        return true;
    }

    // exact optimality test + bounded repair for a vertex candidate: a flow
    // is optimal iff its residual graph has no negative-cost cycle (cycle-
    // canceling criterion). A failed test hands us a negative cycle, which
    // is cancelled exactly by its full residual capacity (Klein step), a few
    // such cancellations fix the arcs the potentials misclassified. returns
    // true iff xv is exactly optimal on exit.
    bool polishVertex_(Graph::ArcMap<double>& xv, int maxPasses) const {
        const double eps = 1e-9;
        Graph::NodeMap<double> dist(g_, 0.0);
        Graph::NodeMap<Arc>    predA(g_, lemon::INVALID);
        Graph::NodeMap<char>   predFwd(g_, 0);

        for (int pass = 0; pass < maxPasses; ++pass) {
            for (Graph::NodeIt v(g_); v != lemon::INVALID; ++v) {
                dist[v] = 0.0;
                predA[v] = lemon::INVALID;
            }
            std::vector<Node> witnesses;
            for (int round = 0; round < n_nodes_; ++round) {
                bool changed = false;
                const bool last = (round == n_nodes_ - 1);
                for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
                    if (u_[e] <= 0) continue;
                    Node s = g_.source(e), t = g_.target(e);
                    if (xv[e] < u_[e] - eps &&
                        dist[s] + cost_[e] < dist[t] - eps) {
                        dist[t] = dist[s] + cost_[e];
                        predA[t] = e; predFwd[t] = 1;
                        changed = true;
                        if (last) witnesses.push_back(t);
                    }
                    if (xv[e] > eps &&
                        dist[t] - cost_[e] < dist[s] - eps) {
                        dist[s] = dist[t] - cost_[e];
                        predA[s] = e; predFwd[s] = 0;
                        changed = true;
                        if (last) witnesses.push_back(s);
                    }
                }
                if (!changed) return true;             // optimal vertex
            }

            // cancel every node-disjoint negative cycle reachable from the
            // witnesses in this predecessor forest (all such cycles are
            // negative)and a single pass can repair dozens of misclassified
            // arcs at once
            Graph::NodeMap<char> seen(g_, 0);
            int cancelled = 0;
            for (Node wtn : witnesses) {
                Node v = wtn;
                while (predA[v] != lemon::INVALID && !seen[v]) {
                    seen[v] = 1;
                    v = predFwd[v] ? g_.source(predA[v]) : g_.target(predA[v]);
                }
                if (predA[v] == lemon::INVALID || seen[v] == 2) continue;
                // v repeated within THIS walk => cycle, mark its nodes with 2
                Node probe = v;
                bool onCycle = true;
                do {
                    if (seen[probe] != 1) { onCycle = false; break; }
                    seen[probe] = 2;
                    probe = predFwd[probe] ? g_.source(predA[probe])
                                           : g_.target(predA[probe]);
                } while (probe != v);
                if (!onCycle) continue;
                double delta = std::numeric_limits<double>::max();
                Node w = v;
                do {
                    Arc e = predA[w];
                    delta = std::min(delta,
                                     predFwd[w] ? u_[e] - xv[e] : xv[e]);
                    w = predFwd[w] ? g_.source(e) : g_.target(e);
                } while (w != v);
                if (delta < 1e-7) continue;
                w = v;
                do {
                    Arc e = predA[w];
                    xv[e] += predFwd[w] ? delta : -delta;
                    w = predFwd[w] ? g_.source(e) : g_.target(e);
                } while (w != v);
                ++cancelled;
            }
            if (cancelled == 0) return false;          // stuck and give up
        }
        return false;                                  // budget exhausted
    }

    // polishPasses: 12 suffices for routine periodic attempts, the terminal
    // slack-guarded exit passes a much larger budget, because there the
    // crossover is the only admissible way to finish (degenerate instances
    // with many near-zero reduced costs need more Klein passes)
    bool crossover_(const Graph::NodeMap<double>& p, int polishPasses = 12) {
        double cmax = 1.0;
        for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
            cmax = std::max(cmax, std::fabs(cost_[e]));
        std::vector<int> cls(g_.maxArcId() + 1, 0);
        Graph::ArcMap<double> xNew(g_, 0.0);
        // the 1e-9 rung keeps the ladder meaningful when cmax is dominated
        // by a big-M artificial cost
        for (double rel : {1e-9, 1e-7, 1e-5, 1e-3, 1e-1}) {
            const double theta = rel * cmax;
            for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e) {
                if (u_[e] <= 0) continue;
                const double cp = cost_[e] - p[g_.source(e)] + p[g_.target(e)];
                cls[g_.id(e)] = (cp > theta) ? 1 : (cp < -theta) ? 2 : 0;
            }
            if (!feasCompletion_(cls, xNew)) continue;
            if (polishVertex_(xNew, polishPasses)) {   // exactly optimal
                for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
                    x_[e] = xNew[e];
                return true;
            }
        }
        return false;
    }

    double ratioOf_(const std::vector<Arc>& cyc) const {
        double aC = 0, bC = 0;
        for (Arc a : cyc) { aC += ralpha_[a]; bC += rbeta_[a]; }
        return aC / bC;
    }

    // called only after the tree oracle found no cycle of ratio <= -1
    // (its answer is approximate, so certificates still require the exact
    // Bellman-Ford probes below)
    RatioCycle minRatioCycle_() {
        RatioCycle rc;
        std::vector<Arc> cur;

        if (probe_(-1.0, cur)) {               // descent schedule
            rc.arcs = cur;
            rc.ratio = ratioOf_(cur);
            // geometric deepening: with a first-found-cycle oracle, plain
            // Dinkelbach (probe at the achieved ratio).
            // probing at twice the achieved ratio doubles the depth per hit.
            // Budget swept over NETGEN/GOTO/GRIDGEN: a single deepening
            // probe keeps the direction-quality benefit on random families
            // while avoiding the expensive near-miss full probs that larger
            // budgets pay on hard (GOTO) instances (caps 8/3/1/0 measured
            // 205/138/111/108 s over the probs subset, with cap 0 being
            // 2.3x worse on the random family)
            for (int k = 0; k < 1; ++k) {
                std::vector<Arc> tmp;
                if (!probe_(2.0 * rc.ratio, tmp)) {
                    rc.certLo = 2.0 * rc.ratio;
                    break;
                }
                rc.arcs = tmp;
                rc.ratio = ratioOf_(tmp);
            }
            for (int k = 0; k < 4; ++k) {      // Dinkelbach polish
                if (!probe_(rc.ratio, cur)) {
                    rc.certLo = rc.ratio;      // bonus if ratio is exact
                    break;
                }
                const double r = ratioOf_(cur);
                if (r > rc.ratio) break;       // numerical noise
                const bool marginal = r > rc.ratio - 0.05 * std::fabs(rc.ratio);
                rc.arcs = cur;
                rc.ratio = r;
                if (marginal) break;           // fine for the move, no
            }                                  // certificate claimed
            return rc;
        }

        rc.certLo = -1.0;                      // update schdule
        double hi = 0.0;
        for (int k = 0; k < 6 && hi - rc.certLo > 0.02; ++k) {
            const double mid = 0.5 * (rc.certLo + hi);
            if (probe_(mid, cur)) {
                rc.arcs = cur;
                rc.ratio = hi = ratioOf_(cur);
            } else {
                rc.certLo = mid;
            }
        }
        return rc;
    }

    // line search 

    struct CycleData {
        double alphaC   = 0;   // a^T h     = alpha(C): directional derivative
        double betaC    = 0;   // ||h||_1   = beta(C)
        double costC    = 0;   // c^T D h   : cost of the cycle in G
        double barrier0 = 0;   // barrier terms of the cycle arcs at lambda = 0
        double hinf     = 0;   // ||h||_inf in the scaled space
        double h22      = 0;   // ||h||_2^2 in the scaled space
        double lamMax   = std::numeric_limits<double>::infinity();
    };

    // computed from the flow itself, so it stays
    // valid when alpha (and with it the scale q/gap) changed after the
    // weights were last refreshed
    CycleData cycleData_(const std::vector<Arc>& cyc, double gap) const {
        CycleData d;
        double gradC = 0;                     // barrier part of alpha(C)
        for (Arc a : cyc) {
            Arc e = rorig_[a];
            const double xe = x_[e], ye = u_[e] - x_[e];
            const double dir = rfwd_[a] ? 1.0 : -1.0;
            gradC      += dir * (1.0 / ye - 1.0 / xe);
            d.betaC    += 1.0 / xe + 1.0 / ye;
            d.costC    += dir * cost_[e];
            d.barrier0 += std::log(xe) + std::log(ye);
            d.hinf      = std::max(d.hinf, std::max(1.0 / xe, 1.0 / ye));
            d.h22      += 1.0 / (xe * xe) + 1.0 / (ye * ye);
            d.lamMax    = std::min(d.lamMax, rfwd_[a] ? ye : xe);
        }
        d.alphaC = (q_ / gap) * d.costC + gradC;   // eq. (5.2) summed over C
        d.lamMax *= k_interior;
        if (d.costC < 0)                      // keep c^T x - alpha > 0
            d.lamMax = std::min(d.lamMax, k_interior * gap / (-d.costC));
        return d;
    }

    // f_alpha(x + lambda t) - f_alpha(x), evaluated from cycle-local terms
    // only (all other barrier terms cancel in the difference)
    double potentialDelta_(const std::vector<Arc>& cyc, const CycleData& d,
                           double gap, double lam) const {
        const double gnew = gap + lam * d.costC;
        if (gnew <= 0) return std::numeric_limits<double>::infinity();
        double barrier = 0;
        for (Arc a : cyc) {
            Arc e = rorig_[a];
            const double xe = x_[e] + (rfwd_[a] ? lam : -lam);
            const double ye = u_[e] - xe;
            if (xe <= 0 || ye <= 0)
                return std::numeric_limits<double>::infinity();
            barrier += std::log(xe) + std::log(ye);
        }
        return q_ * (std::log(gnew) - std::log(gap)) - (barrier - d.barrier0);
    }

    // Step 4: minimize the exact potential difference along the cycle by
    // golden-section search on [0, lamMax] (the potential is smooth there
    // and grows to +infinity at the feasibility boundary, so the minimum is
    // interior), safeguarded by the explicit step of eq. (2.6):
    //     lambda = -a^T h / (4 ||h||_2^2)   if -a^T h ||h||_inf / ||h||_2^2 <= 2
    //     lambda = 1 / (2 ||h||_inf)        otherwise,
    // which by Theorem 2.1 decreases the potential by >= 1/32 whenever the
    // cycle ratio is <= -1/2, so the search never returns a worse step.
    double lineSearch_(const std::vector<Arc>& cyc, const CycleData& d,
                       double gap) const {
        if (d.alphaC >= 0 || d.lamMax <= 0) return 0;

        double lamSafe = (-d.alphaC * d.hinf / d.h22 <= 2.0)
                             ? -d.alphaC / (4.0 * d.h22)
                             : 1.0 / (2.0 * d.hinf);
        lamSafe = std::min(lamSafe, d.lamMax);

        double bestLam   = lamSafe;
        double bestDelta = potentialDelta_(cyc, d, gap, lamSafe);

        const double invphi = 0.6180339887498949;
        double a = 0.0, b = d.lamMax;
        double x1 = b - invphi * (b - a), x2 = a + invphi * (b - a);
        double f1 = potentialDelta_(cyc, d, gap, x1);
        double f2 = potentialDelta_(cyc, d, gap, x2);
        for (int k = 0; k < 48; ++k) {
            if (f1 < bestDelta) { bestDelta = f1; bestLam = x1; }
            if (f2 < bestDelta) { bestDelta = f2; bestLam = x2; }
            if (f1 <= f2) {
                b = x2; x2 = x1; f2 = f1;
                x1 = b - invphi * (b - a);
                f1 = potentialDelta_(cyc, d, gap, x1);
            } else {
                a = x1; x1 = x2; f1 = f2;
                x2 = a + invphi * (b - a);
                f2 = potentialDelta_(cyc, d, gap, x2);
            }
        }
        return bestDelta < 0 ? bestLam : 0.0;
    }

    // periodic finish attempt: potentials from the pure residual costs give
    // a weak-duality bound and feed the complementary-slackness crossover,
    // both are safe for any potentials, so failed attempts cost only one
    // capped SPFA.  Returns true when provably optimal (x_ may have been
    // replaced by an exact vertex).
    bool periodicFinish_(double& alphaS, double cS, double& gap) {
        Graph::NodeMap<double> p(g_, 0.0);
        const double lb = cost_dual_bound_(p);
        if (lb > alphaS) {
            if (verbose_)
                std::cout << "  [dual bound] it " << iteration << ": alpha "
                          << alphaS << " -> " << lb << " (gap " << gap
                          << " -> " << cS - lb << ")\n";
            alphaS = lb;
            gap = cS - alphaS;
            if (gap <= tol_) return true;
        }
        if (crossover_(p)) {
            if (verbose_)
                std::cout << "  [crossover] it " << iteration
                          << ": exact optimal vertex verified (residual "
                             "no-negative-cycle test); stopping with "
                             "displayed gap still " << gap << "\n";
            return true;
        }
        return false;
    }

    // the potential reduction loop (Algorithm 3.1) 
    //
    // In both phases alpha is a lower bound on the optimum, tightened by
    // the adaptive Theorem-3.3 update whenever the certified min ratio
    // exceeds -1.
    //
    //  phase1 == false (Phase 2): stops when the gap c^T x - alpha <= tol_.
    //  phase1 == true  (Phase 1): starts from alpha = 0, the exact auxiliary
    //      optimum of a feasible instance.  Stops Optimal once the auxiliary
    //      cost c^T x <= phase1Stop.Every bound update certifies (Thm 3.3)
    //      that the auxiliary optimum is >= alpha > 0, so once alpha (or the
    //      squeeze c^T x - gap-width) passes phase1Stop/2 while c^T x is
    //      still above phase1Stop, the instance is provably infeasible 
    //      this is exactly the paper's "alpha is updated during the
    //      algorithm" criterion (Section 4).
    Status iterate_(double alphaS, bool phase1, double phase1Stop) {
        iteration = 0;
        cycle_steps = 0;
        slack_defer_ = 0;
        int stalls = 0;
        double cS = 0;
        while (iteration < max_iter_) {
            ++iteration;

            // c^T x is maintained incrementally.
            // a periodic full recomputation bounds floating-point drift
            if (iteration % 256 == 1) {
                cS = 0;
                for (Graph::ArcIt e(g_); e != lemon::INVALID; ++e)
                    cS += cost_[e] * x_[e];
            }
            double gap = cS - alphaS;

            if (verbose_)
                std::cout << (phase1 ? "phase1" : "phase2")
                          << " it " << iteration << "  gap " << gap << '\n';

            if (phase1) {
                if (cS <= phase1Stop) return Status::OPTIMAL;
                // aux optimum >= alphaS, or is squeezed into a tiny gap
                // above phase1Stop: no feasible flow exists
                if (alphaS > 0.5 * phase1Stop) return Status::Infeasible;
                if (gap <= 0.5 * phase1Stop)   return Status::Infeasible;
                if (gap <= 0) return Status::OPTIMAL;      // numerical safety
            } else if (gap <= tol_) {
                // gap-based optimality is only meaningful when the flow is
                // essentially conserving: with material Phase-1 slack the
                // interior cost can undercut the true optimum and the dual
                // bound may cross it (gap <= 0). Then only an exactly
                // repaired and verified vertex is accepted, otherwise the
                // invalidated bound is retreated and iteration continues.
                if (slack_s_ * (cmax_ + 1.0) <= tol_) return Status::OPTIMAL;
                {
                    Graph::NodeMap<double> p(g_, 0.0);
                    cost_dual_bound_(p);
                    if (crossover_(p, 64 + n_nodes_ / 2)) {
                        if (verbose_)
                            std::cout << "  [crossover] it " << iteration
                                      << ": exact vertex accepted at the "
                                         "slack-guarded exit\n";
                        return Status::OPTIMAL;
                    }
                }
                if (verbose_)
                    std::cout << "  [slack guard] it " << iteration
                              << ": gap <= tol but conservation slack "
                              << slack_s_ << " is material and the crossover "
                                 "failed; deferring acceptance\n";
                if (++slack_defer_ > 50) return Status::IterationLimit;
                alphaS = cS - 2.0 * std::max(tol_, 1.0);
                gap = cS - alphaS;
            }

            compute_weights_(gap);

            bool progressed = false;

            // batched tree moves first: one scan, up to k_batch_ disjoint
            // cycle steps, no Bellman-Ford at all
            if (treeBatchMoves_(alphaS, cS) > 0) {
                if (!phase1 && iteration % 100 == 0)
                    if (periodicFinish_(alphaS, cS, gap))
                        return Status::OPTIMAL;
                stalls = 0;
                continue;
            }

            RatioCycle rc = minRatioCycle_();

            // adaptive Theorem-3.3 bound update.  A certified lower bound
            // certLo > -1 on the min ratio means every cycle has ratio > -s
            // for s = -certLo + eps < 1, so the bound can be pushed (the
            // paper fixes s = 1/2, Alg. 3.1 Step 3, only so that the plain
            // nonpositive-cycle oracle of Section 5 suffices; the adaptive s
            // cuts the gap by (1+s)/2 -- close to 1/2 near centrality -- and
            // may fire in every iteration):
            //     alpha := (1-s)/2 c^T x + (1+s)/2 alpha        (eq. (3.11))
            if (rc.certLo > -1.0) {
                // weak-duality bound from the certified cycle-free weights
                // (uses the same gap the weights were computed with)
                Graph::NodeMap<double> p(g_, 0.0);
                const double lb = dual_bound_(rc.certLo, gap, p);
                const double s = std::min(1.0 - 1e-12,
                                          std::max(1e-9, -rc.certLo + 1e-9));
                // Theorem 3.3 for general q >= 4m: gap factor 2m(1+s)/q
                // (the paper's (1+s)/2 is the q = 4m case)
                const double f = 2.0 * m_free_ * (1.0 + s) / q_;
                alphaS = cS - f * gap;
                if (lb > alphaS) alphaS = lb;
                if (verbose_)
                    std::cout << "  [Thm 3.3] it " << iteration
                              << ": certified min ratio " << rc.certLo
                              << ", dual bound " << lb << ", gap " << gap
                              << " -> " << cS - alphaS << "\n";
                gap = cS - alphaS;
                progressed = true;
                if (!phase1 && crossover_(p)) {
                    if (verbose_)
                        std::cout << "  [crossover] it " << iteration
                                  << ": exact optimal vertex verified; "
                                     "stopping with displayed gap still "
                                  << gap << "\n";
                    return Status::OPTIMAL;
                }
            }

            // periodic finish attempt (Phase 2)
            if (!phase1 && iteration % 100 == 0) {
                if (periodicFinish_(alphaS, cS, gap)) return Status::OPTIMAL;
                // second potential source: a certificate at the achieved min
                // ratio itself (the least negative lambda that can be
                // certified, hence the least barrier noise in the labels)
                if (!rc.arcs.empty()) {
                    std::vector<Arc> dummy;
                    if (!probe_(rc.ratio, dummy)) {
                        Graph::NodeMap<double> p2(g_, 0.0);
                        const double lb2 = dual_bound_(rc.ratio, gap, p2);
                        if (lb2 > alphaS) {
                            if (verbose_)
                                std::cout << "  [dual bound/param] it "
                                          << iteration << ": alpha " << alphaS
                                          << " -> " << lb2 << " (gap " << gap
                                          << " -> " << cS - lb2 << ")\n";
                            alphaS = lb2;
                            gap = cS - alphaS;
                            if (gap <= tol_) return Status::OPTIMAL;
                        }
                        if (crossover_(p2)) {
                            if (verbose_)
                                std::cout << "  [crossover] it " << iteration
                                          << ": exact optimal vertex "
                                             "verified; stopping with "
                                             "displayed gap still "
                                          << gap << "\n";
                            return Status::OPTIMAL;
                        }
                    }
                }
            }

            // by Theorem 3.2 a cycle of ratio <= -1 exists whenever
            // alpha = alpha* and x is not yet optimal, so between bound
            // updates the min-ratio cycle keeps descending the potential
            if (!rc.arcs.empty()) {
                // alphaC is recomputed for the possibly updated gap
                CycleData d = cycleData_(rc.arcs, gap);
                if (d.alphaC < 0) {
                    const double lam = lineSearch_(rc.arcs, d, gap);
                    if (lam > 0) {
                        for (Arc a : rc.arcs) {
                            Arc e = rorig_[a];
                            x_[e] += rfwd_[a] ? lam : -lam;
                            // rounding guard only (see treeBatchMoves_)
                            const double eps = 1e-15 * std::max(1.0, u_[e]);
                            x_[e] = std::min(std::max(x_[e], eps), u_[e] - eps);
                        }
                        cS += lam * d.costC;           // incremental c^T x
                        progressed = true;
                        ++cycle_steps;
                    }
                }
            }

            if (!progressed) {
                if (++stalls >= 5) return Status::IterationLimit;
            } else {
                stalls = 0;
            }
        }
        return Status::IterationLimit;
    }
};
