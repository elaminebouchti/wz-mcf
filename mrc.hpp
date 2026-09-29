/* mrc.hpp Wallacher's minimum-ratio cycle canceling (reference version).

identical to the original wallacher.hpp except for the public counters marked
"bench" below, which expose the iteration count to the benchmark harness.
the algorithm itself is unchanged.

Note: this is the naive reference implementation.  On the GOTO family
from n = 1024 upwards it does not terminate in reasonable time.

*/
#pragma once

#include <vector>
#include <limits>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <lemon/list_graph.h>
#include <lemon/network_simplex.h>
#include <lemon/bellman_ford.h>
#include <lemon/howard_mmc.h>
#include <lemon/path.h>
#include "bfcf_negative_cycle.hpp"

using namespace std;
using namespace lemon;

class MinRatCycleCanceling{
    public:
    using Graph = ListDigraph;
    using Arc = ListDigraph::Arc;
    using Node = ListDigraph::Node;
    enum Status {OPTIMAL, INFEASIBLE};

    // public counters.
    // one iteration cancels exactly one cycle, so iterations and
    // cycle steps coincide for this algorithm.
    long long iterations = 0;

    private:
    const Graph& g;
    const Graph::ArcMap<double>& lower;
    const Graph::ArcMap<double>& capacity;
    const Graph::ArcMap<double>& cost;
    const Graph::NodeMap<double>& supply;
    // flow on original Graph
    Graph::ArcMap<double> flow;
    // residual Graph
    Graph rg;
    Graph::ArcMap<double> res_cap;
    Graph::ArcMap<double> res_cost;
    Graph::ArcMap<double> res_weight;
    Graph::ArcMap<Arc> res_revers;
    Graph::ArcMap<Arc> org_arc;
    Graph::ArcMap<bool> is_forward;
    Graph::NodeMap<Node> node_ref;
    // helpvariables for the algotithms
    // parametric_cost w.r.t a given ratio lambda
    Graph::ArcMap<double> parametric_cost;
    Graph::ArcMap<Arc> fwd_residual_arc;
    Graph::ArcMap<Arc> bwd_residual_arc;
    double lower_bound;
    int idx = 0;
    public:

    MinRatCycleCanceling(const Graph& g,
                         const Graph::ArcMap<double>& lower,
                         const Graph::ArcMap<double>& capacity,
                         const Graph::ArcMap<double>& cost,
                         const Graph::NodeMap<double>& supply):
                         g(g), lower(lower), capacity(capacity), cost(cost), supply(supply),
                         flow(g, 0),
                         res_cap(rg), res_cost(rg), res_weight(rg),
                         res_revers(rg), org_arc(rg),is_forward(rg), node_ref(g),
                         parametric_cost(rg), fwd_residual_arc(g, INVALID), bwd_residual_arc(g, INVALID){
                            double max_cost = 0, max_cap = 1;
                            for(Graph::ArcIt m(g); m != INVALID; ++m){
                                max_cost +=(cost[m] < 0 ? -cost[m] : cost[m]);
                                max_cap = max(max_cap, capacity[m]);
                            }
                            lower_bound = -2.0 * double(max_cost) * double(max_cap);
                         }

    double get_flow_cost(){
        long long total = 0;
        for(Graph::ArcIt m(g); m != INVALID; ++m){
            total += flow[m] * cost[m];
        }
        return total;
    }

    double get_path_cost(Path<Graph>& path){
        double total_cost = 0;
        for(Path<Graph>::ArcIt m(path); m != INVALID; ++m){
            total_cost += res_cost[m];
        }
        return total_cost;  
    }

    double get_path_weight(Path<Graph>& path){
        double total_weight = 0;
        for(Path<Graph>::ArcIt m(path); m != INVALID; ++m){
            total_weight += res_weight[m];
        }
        return total_weight;
    }

    NetworkSimplex<Graph, double, double>::ProblemType find_feasible_flow(){
        Graph::ArcMap<double> zero_cost(g, 0);
        NetworkSimplex<Graph, double, double> ns(g);
        ns.lowerMap(lower).upperMap(capacity).costMap(zero_cost).supplyMap(supply);
        auto status = ns.run();
        if(status == NetworkSimplex<Graph, double, double>::OPTIMAL){
            for(Graph::ArcIt m(g); m != INVALID; ++m){
                flow[m] = ns.flow(m);
            }
        return status;
        }
    return status;
    }                     
    
    void build_initial_residual(){
        rg.clear();

         for(int i = 0; i < countNodes(g); i++){
            Node v = rg.addNode();
            Node u = g.nodeFromId(i);  
            node_ref[u] = v;
            }

        for(Graph::ArcIt m(g); m != INVALID; ++m){
            fwd_residual_arc[m] = INVALID;
            bwd_residual_arc[m] = INVALID;
            update_residual_arc(m);
        }
    }

    void update_residual_arc(Arc m){
        if(fwd_residual_arc[m] != INVALID){
            rg.erase(fwd_residual_arc[m]);
            fwd_residual_arc[m] = INVALID;
        }
        if(bwd_residual_arc[m] != INVALID){
            rg.erase(bwd_residual_arc[m]);
            bwd_residual_arc[m] = INVALID;
        }

        Node src = node_ref[g.source(m)];
        Node dst = node_ref[g.target(m)];
        long long fwd_cap = capacity[m] - flow[m];
        long long bwd_cap = flow[m];

        Arc new_fwd = INVALID, new_bwd = INVALID;

        if(fwd_cap > 0){
            new_fwd = rg.addArc(src, dst);
            res_cap[new_fwd] = fwd_cap;
            is_forward[new_fwd] = true;
            res_cost[new_fwd] = cost[m];
            res_weight[new_fwd] = 1.0 / static_cast<double>(fwd_cap);
            org_arc[new_fwd] = m;
            fwd_residual_arc[m] = new_fwd;
        }
        if(bwd_cap > 0){
            new_bwd = rg.addArc(dst, src);
            res_cap[new_bwd] = bwd_cap;
            is_forward[new_bwd] = false;
            res_cost[new_bwd] = -cost[m];
            res_weight[new_bwd] = 1.0 / static_cast<double>(bwd_cap);
            org_arc[new_bwd] = m;
            bwd_residual_arc[m] = new_bwd;
        }

        if(new_fwd != INVALID) res_revers[new_fwd] = new_bwd;
        if(new_bwd != INVALID) res_revers[new_bwd] = new_fwd;
    }

    Path<Graph> find_negativ_cycle(){
        Path<Graph> neg_cycle;
        if(idx == 1){
            BellmanFord<Graph, Graph::ArcMap<double>> bf(rg, parametric_cost);
            bf.init(0);
            for(Graph::NodeIt n(rg); n != INVALID; ++n){
                bf.addSource(n, 0);
            }
            for(int i = 0; i < countNodes(rg); i++){
                bf.processNextRound();
            }
            neg_cycle = bf.negativeCycle();
            return neg_cycle;
        }
        NetworkSimplex<Graph, long long, long long> ns(rg);
        Graph::ArcMap<long long> cap_(rg, 1.0);
        Graph::NodeMap<long long> supply_(rg, 0.0);
        Graph::ArcMap<long long> lower_(rg, 0.0);
        ns.lowerMap(lower_).upperMap(cap_).costMap(parametric_cost).supplyMap(supply_);
        ns.run();
        for(Graph::ArcIt m(rg); m != INVALID; ++m){
            if(ns.flow(m) > 0){
                neg_cycle.addFront(m);
            }
        }
        return neg_cycle;
        
    }
   
    void compute_parametric_cost(const double& lambda){
        for(Graph::ArcIt m(rg); m != INVALID; ++m){
            parametric_cost[m] = res_cost[m] - lambda * res_weight[m];
        }
    }

    Path<Graph> find_min_ratio_cycle(){

        Path<Graph> neg_cycle;
        double lambda = 0.0;

        Path<Graph> best; bool found = false;

        double tol = 1e-9;
        long long scans;

        double neg_cycle_ratio;
        Graph::ArcMap<long long> cap_(rg, 1.0);
        Graph::NodeMap<long long> supply_(rg, 0.0);
        while(true){
            compute_parametric_cost(lambda);
            bfcfNegativeCycle(rg, parametric_cost, &scans, &neg_cycle);
            //neg_cycle = find_negativ_cycle();
                if(!neg_cycle.empty()){
                    best = neg_cycle;
                    found = true;
                    neg_cycle_ratio = get_path_cost(neg_cycle) / get_path_weight(neg_cycle);
                    if(neg_cycle_ratio >= lambda - tol) break;
                    lambda = neg_cycle_ratio;
                }
                else{
                    break;
                }                 
            }
        return found ? best : Path<Graph>();
    }

    vector<Arc> augument_along_path(Path<Graph>& path){
        
        double bottleneck = numeric_limits<double>::max();
        for(Path<Graph>::ArcIt m(path); m != INVALID; ++m){
            bottleneck = min(bottleneck, res_cap[m]);
        }

        vector<Arc> touched;
        for(Path<Graph>::ArcIt m(path); m != INVALID; ++m){

            res_cap[m] -= bottleneck;

            if(res_revers[m] != INVALID){
                res_cap[res_revers[m]] += bottleneck;
            }

            Arc org = org_arc[m];
            if(org != INVALID){
                if(is_forward[m]){
                    flow[org] += bottleneck;
                }
                else{ 
                    flow[org] -= bottleneck;
                }
                touched.push_back(org);
            }
        }
        return touched;
    }

    Status run(){
        int iter = 0;
        iterations = 0;   // bench
        auto algo_status = find_feasible_flow();
        if(algo_status != NetworkSimplex<Graph, long long, long long>::OPTIMAL){
            return INFEASIBLE;
        }

        build_initial_residual();
    
        Path<Graph> neg_cycle;

        while(true){

            neg_cycle = find_min_ratio_cycle();

            if(neg_cycle.empty()){
                //cout << "optimal solution is found with cost : " << get_flow_cost() << "\n";
                //cout << "number of iterations : " << iter << "\n";
                return OPTIMAL;
            }
            vector<Arc> touched = augument_along_path(neg_cycle);
            for(Arc m: touched) update_residual_arc(m);
            iter++;
            ++iterations;   // bench
        }
    }

    void print_res() const{
        for(Graph::ArcIt m(rg); m != INVALID; ++m){
            cout << rg.id(rg.source(m)) << " " << rg.id(rg.target(m)) << " "
            << res_cap[m] << " " << res_cost[m] << " " << is_forward[m] << " \n"; 
        }
    }

    void print_flow(){
        for(Graph::ArcIt m(g); m != INVALID; ++m){
            cout << g.id(g.source(m)) << " " << g.id(g.target(m))
            << " " << flow[m] << "\n";
        }
    }
};
