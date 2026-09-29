/* benchmark.cpp -- the benchmark harness for Chapter 4.

runs any subset of
    ns       LEMON NetworkSimplex          (reference optimum + baseline time)
    wz       Wallacher-Zimmermann IPM      (wallacher_zimmermann.hpp)
    mrcfast  min-ratio cycle canceling     (mrc_fast.hpp)
    mrc      min-ratio cycle canceling     (mrc.hpp, naive reference)
on one or more DIMACS min-cost-flow instances, and appends one CSV row per
(instance, solver) pair.  Every run is verified against the NetworkSimplex
optimum computed on the same instance.

build:
  g++ -O2 -std=c++17 -w -I . -I <path-to>/lemon/include benchmark.cpp -o benchmark

Usage:
  ./benchmark results/final.csv instances/first.min [more.min ...]
  ./benchmark results/final.csv instances/netgen8_kk_4096.min --solvers wz,mrcfast
  ./benchmark results/final.csv instances/small.min --solvers ns,wz,mrcfast,mrc --reps 3

options:
  -solvers <list>   comma-separated, default "ns,wz,mrcfast"
  -reps N           repetitions per solver, fastest kept (default 1)
  -append           append to the CSV instead of overwriting it

note: the "mrc" solver is the naive reference implementation and does
not terminate in reasonable time on the larger GOTO instances.  It is not
part of the default solver set for that reason.

*/

#include "wallacher_zimmermann.hpp"
#include "mrc_fast.hpp"
#include "mrc.hpp"

#include <lemon/list_graph.h>
#include <lemon/network_simplex.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

static double msSince(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// one row of the output CSV.  Fields that do not apply to a solver stay at
// their sentinel value and are written as an empty cell.
struct Row {
    std::string instance, solver, status, ok;
    long long n = 0, m = 0, L = 0;
    long long cost = 0, ref = 0;
    long long outer_iters = -1, cycle_steps = -1, probes = -1;
    double ms = 0;
    // Wallacher-Zimmermann only: the phase split
    long long p1_iters = -1, p1_steps = -1, p2_iters = -1, p2_steps = -1;
    double p1_ms = -1, p2_ms = -1;
};

static std::string cell(long long v) {
    return v < 0 ? std::string() : std::to_string(v);
}
static std::string cell(double v) {
    if (v < 0) return std::string();
    std::ostringstream o; o << v; return o.str();
}

// DIMACS reader
static bool loadDimacs(const std::string& fn,
                       lemon::ListDigraph& g,
                       lemon::ListDigraph::NodeMap<double>& supply,
                       lemon::ListDigraph::ArcMap<double>& lower,
                       lemon::ListDigraph::ArcMap<double>& cap,
                       lemon::ListDigraph::ArcMap<double>& cost,
                       long long& nN, long long& nM) {
    std::vector<lemon::ListDigraph::Node> nodes;
    std::ifstream file(fn);
    if (!file.is_open()) return false;
    std::string line;
    nN = nM = 0;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == 'c') continue;
        std::istringstream ss(line);
        char t; ss >> t;
        if (t == 'p') {
            std::string pt; ss >> pt >> nN >> nM;
            nodes.resize(nN);
            for (long long i = 0; i < nN; ++i) {
                nodes[i] = g.addNode();
                supply[nodes[i]] = 0;
            }
        } else if (t == 'n') {
            long long id; double s; ss >> id >> s;
            supply[nodes[id - 1]] = s;
        } else if (t == 'a') {
            long long s, d; double lo, up, c; ss >> s >> d >> lo >> up >> c;
            lemon::ListDigraph::Arc e = g.addArc(nodes[s - 1], nodes[d - 1]);
            lower[e] = lo; cap[e] = up; cost[e] = c;
        }
    }
    return nN > 0;
}

// input bit length, same definition used throughout the thesis.
static long long bitLength(const lemon::ListDigraph& g,
                           const lemon::ListDigraph::ArcMap<double>& lower,
                           const lemon::ListDigraph::ArcMap<double>& cap,
                           const lemon::ListDigraph::ArcMap<double>& cost,
                           const lemon::ListDigraph::NodeMap<double>& supply) {
    double L = 0;
    for (lemon::ListDigraph::ArcIt e(g); e != lemon::INVALID; ++e) {
        L += std::ceil(std::log2(std::fabs(cost[e]) + 1));
        L += std::ceil(std::log2(cap[e] + 1));
        L += std::ceil(std::log2(lower[e] + 1));
    }
    for (lemon::ListDigraph::NodeIt v(g); v != lemon::INVALID; ++v)
        L += std::ceil(std::log2(std::fabs(supply[v]) + 1));
    return (long long)L;
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    std::string solverList = "ns,wz,mrcfast";
    int reps = 1;
    bool append = false;

    std::vector<std::string> files;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--solvers" && i + 1 < args.size()) { solverList = args[++i]; }
        else if (args[i] == "--reps" && i + 1 < args.size()) { reps = std::stoi(args[++i]); }
        else if (args[i] == "--append") { append = true; }
        else files.push_back(args[i]);
    }
    if (files.size() < 2) {
        std::cerr << "usage: benchmark <out.csv> <instance.min> [more.min ...] "
                     "[--solvers ns,wz,mrcfast,mrc] [--reps N] [--append]\n";
        return 1;
    }
    const std::string outCsv = files.front();
    files.erase(files.begin());

    auto wants = [&](const std::string& s) {
        return solverList.find(s) != std::string::npos;
    };
    // "mrc" is a substring of "mrcfast", so test it explicitly
    bool wantMrc = false;
    {
        std::istringstream ss(solverList); std::string tok;
        while (std::getline(ss, tok, ',')) if (tok == "mrc") wantMrc = true;
    }

    std::ofstream csv(outCsv, append ? std::ios::app : std::ios::trunc);
    if (!csv.is_open()) { std::cerr << "cannot write " << outCsv << "\n"; return 1; }
    if (!append) {
        csv << "instance,n,m,L,solver,status,cost,ref,ok,"
               "outer_iters,cycle_steps,probes,ms,"
               "p1_iters,p1_cycle_steps,p1_ms,p2_iters,p2_cycle_steps,p2_ms\n";
    }

    auto emit = [&](const Row& r) {
        csv << r.instance << ',' << r.n << ',' << r.m << ',' << r.L << ','
            << r.solver << ',' << r.status << ',' << r.cost << ',' << r.ref << ','
            << r.ok << ',' << cell(r.outer_iters) << ',' << cell(r.cycle_steps) << ','
            << cell(r.probes) << ',' << r.ms << ','
            << cell(r.p1_iters) << ',' << cell(r.p1_steps) << ',' << cell(r.p1_ms) << ','
            << cell(r.p2_iters) << ',' << cell(r.p2_steps) << ',' << cell(r.p2_ms) << '\n';
        csv.flush();
        std::cout << "  " << r.solver << ": " << r.status
                  << "  cost=" << r.cost << " (" << r.ok << ")";
        if (r.cycle_steps >= 0) std::cout << "  steps=" << r.cycle_steps;
        std::cout << "  " << r.ms << " ms\n" << std::flush;
    };

    for (const std::string& fn : files) {
        lemon::ListDigraph g;
        lemon::ListDigraph::ArcMap<double> lower(g), cap(g), cost(g);
        lemon::ListDigraph::NodeMap<double> supply(g);
        long long nN = 0, nM = 0;
        if (!loadDimacs(fn, g, supply, lower, cap, cost, nN, nM)) {
            std::cerr << "cannot read " << fn << ", skipped\n";
            continue;
        }
        const long long L = bitLength(g, lower, cap, cost, supply);
        std::cout << fn << "  (n=" << nN << ", m=" << nM << ")\n" << std::flush;

        //  reference optimum (always computed, timed only if requested)
        double nsMs = 0;
        long long ref = 0;
        {
            auto t0 = Clock::now();
            lemon::NetworkSimplex<lemon::ListDigraph, double, double> ns(g);
            ns.lowerMap(lower).upperMap(cap).costMap(cost).supplyMap(supply);
            auto st = ns.run();
            auto t1 = Clock::now();
            nsMs = msSince(t0, t1);
            if (st != lemon::NetworkSimplex<lemon::ListDigraph, double, double>::OPTIMAL) {
                std::cerr << fn << ": NetworkSimplex reports no optimum, skipped\n";
                continue;
            }
            ref = (long long)llround(ns.totalCost());
        }

        Row base;
        base.instance = fn; base.n = nN; base.m = nM; base.L = L; base.ref = ref;

        //  NetworkSimplex
        if (wants("ns")) {
            double best = nsMs;
            for (int r = 1; r < reps; ++r) {
                auto t0 = Clock::now();
                lemon::NetworkSimplex<lemon::ListDigraph, double, double> ns(g);
                ns.lowerMap(lower).upperMap(cap).costMap(cost).supplyMap(supply);
                ns.run();
                best = std::min(best, msSince(t0, Clock::now()));
            }
            Row r = base;
            r.solver = "ns"; r.status = "OPTIMAL"; r.cost = ref; r.ok = "OK"; r.ms = best;
            emit(r);
        }

        //  Wallacher-Zimmermann
        if (wants("wz")) {
            Row r = base; r.solver = "wz";
            double best = std::numeric_limits<double>::max();
            for (int k = 0; k < reps; ++k) {
                WallacherZimmermann wz(g, lower, cap, cost, supply);
                wz.max_iterations(500000);
                auto t0 = Clock::now();
                bool feas = wz.find_initial_interior_flow();
                auto t1 = Clock::now();
                const long long p1i = wz.iteration, p1c = wz.cycle_steps;
                if (!feas) { r.status = "PHASE1_INFEASIBLE"; r.ok = "FAIL"; break; }
                auto st = wz.run();
                auto t2 = Clock::now();
                const long long p2i = wz.iteration, p2c = wz.cycle_steps;

                r.p1_iters = p1i; r.p1_steps = p1c; r.p1_ms = msSince(t0, t1);
                r.p2_iters = p2i; r.p2_steps = p2c; r.p2_ms = msSince(t1, t2);
                r.outer_iters = p1i + p2i;
                r.cycle_steps = p1c + p2c;
                r.cost = (long long)llround(wz.get_flow_cost());
                r.status = (st == WallacherZimmermann::Status::OPTIMAL)
                             ? "OPTIMAL" : "NOT_OPTIMAL";
                r.ok = (r.status == "OPTIMAL" && r.cost == ref) ? "OK" : "FAIL";
                best = std::min(best, r.p1_ms + r.p2_ms);
            }
            r.ms = (best == std::numeric_limits<double>::max()) ? 0 : best;
            emit(r);
        }

        //  min-ratio cycle canceling, optimized
        if (wants("mrcfast")) {
            Row r = base; r.solver = "mrcfast";
            double best = std::numeric_limits<double>::max();
            for (int k = 0; k < reps; ++k) {
                MinRatCycleCancelingFast mrc(g, lower, cap, cost, supply);
                auto t0 = Clock::now();
                auto st = mrc.run();
                double ms = msSince(t0, Clock::now());
                r.outer_iters = mrc.iterations;
                r.cycle_steps = mrc.cancellations;
                r.probes = mrc.probes;
                r.cost = (long long)llround(mrc.get_flow_cost());
                r.status = (st == MinRatCycleCancelingFast::Status::Optimal)
                             ? "OPTIMAL" : "NOT_OPTIMAL";
                r.ok = (r.status == "OPTIMAL" && r.cost == ref) ? "OK" : "FAIL";
                best = std::min(best, ms);
            }
            r.ms = best;
            emit(r);
        }

        //  min-ratio cycle canceling, naive reference
        if (wantMrc) {
            Row r = base; r.solver = "mrc";
            double best = std::numeric_limits<double>::max();
            for (int k = 0; k < reps; ++k) {
                MinRatCycleCanceling mrc(g, lower, cap, cost, supply);
                auto t0 = Clock::now();
                auto st = mrc.run();
                double ms = msSince(t0, Clock::now());
                r.outer_iters = mrc.iterations;
                r.cycle_steps = mrc.iterations;   // one cycle per iteration
                r.cost = (long long)llround(mrc.get_flow_cost());
                r.status = (st == MinRatCycleCanceling::OPTIMAL)
                             ? "OPTIMAL" : "NOT_OPTIMAL";
                r.ok = (r.status == "OPTIMAL" && r.cost == ref) ? "OK" : "FAIL";
                best = std::min(best, ms);
            }
            r.ms = best;
            emit(r);
        }
    }

    std::cout << "\nwrote " << outCsv << "\n";
    return 0;
}
