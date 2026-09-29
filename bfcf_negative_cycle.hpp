/* bfcf_negative_cycle.hpp

Bellman-Ford-Moore (FIFO label-correcting) + BFCF cycle check
("follow path to the root"), ported directly onto LEMON graph types.
this is the naive/expensive baseline in the Cherkassky-Goldberg
taxonomy: every relaxation that updates a parent pointer triggers
an O(n) walk up the parent chain looking for the just-relaxed node
itself.

how to use:
  long long scans;
  lemon::Path<Graph> cycle;
  bool found = bfcfNegativeCycle(g, cost, source, &scans, &cycle);  // single-source
  bool found = bfcfNegativeCycle(g, cost, &scans, &cycle);         // multi-source
  // cycle is left untouched if found==false, or if you pass nullptr
  // (the default) for it existence+scans-only costs nothing extra.
  // iterate with: for (lemon::Path<Graph>::ArcIt a(cycle); a != lemon::INVALID; ++a)

*/

#pragma once

#include <lemon/core.h>
#include <lemon/path.h>
#include <deque>
#include <vector>
#include <limits>

namespace bfcf_detail {

template <typename GR, typename CostMap,
          typename Value = typename CostMap::Value>
bool bfcfNegativeCycleImpl(
    const GR& g,
    const CostMap& cost,
    const std::vector<typename GR::Node>& roots,
    long long* scans_out,
    lemon::Path<GR>* cycle_out)
{
    typedef typename GR::Node     Node;
    typedef typename GR::Arc      Arc;
    typedef typename GR::NodeIt   NodeIt;
    typedef typename GR::OutArcIt OutArcIt;

    typename GR::template NodeMap<Value> dist(g);
    typename GR::template NodeMap<Node>  parent(g);
    typename GR::template NodeMap<Arc>   parentArc(g);
    typename GR::template NodeMap<bool>  inQueue(g, false);

    const Value VERY_FAR = std::numeric_limits<Value>::max() / 4;

    int n_nodes = 0;
    for (NodeIt n(g); n != lemon::INVALID; ++n) {
        dist[n] = VERY_FAR;
        ++n_nodes;
    }

    std::deque<Node> queue;
    for (size_t k = 0; k < roots.size(); ++k) {
        dist[roots[k]] = Value();
        parent[roots[k]] = roots[k];   // self loop guard marks "is a root"
        queue.push_back(roots[k]);
        inQueue[roots[k]] = true;
    }

    long long scans = 0;

    while (!queue.empty()) {
        Node from = queue.front();
        queue.pop_front();
        inQueue[from] = false;

        // mirrors bfp.c's "parent-checking" skip: don't scan from a
        // node whose own parent is still pending in this pass
        if (inQueue[parent[from]]) continue;

        ++scans;
        for (OutArcIt a(g, from); a != lemon::INVALID; ++a) {
            Node to = g.target(a);

            // self loop with negative cost: a length-1 cycle, handle
            // directly since it can't be found by walking parent[]
            if (to == from && cost[a] < Value()) {
                if (scans_out) *scans_out = scans;
                if (cycle_out) { cycle_out->clear(); cycle_out->addBack(a); }
                return true;
            }

            Value dist_new = dist[from] + cost[a];

            if (dist_new < dist[to]) {
                dist[to] = dist_new;
                parent[to] = from;
                parentArc[to] = a;

                //  BFCF check: walk from "from" up to the root,
                //      looking for "to" reappearing as its own ancestor
                Node walk = from;
                bool cycle = false;
                for (int steps = 0; steps <= n_nodes; ++steps) {
                    if (walk == to) { cycle = true; break; }
                    if (parent[walk] == walk) break;   // reached a root
                    walk = parent[walk];
                }
                if (cycle) {
                    if (scans_out) *scans_out = scans;
                    if (cycle_out) {
                        // build the path directly in forward order: the
                        // closing arc goes on the back first, then we
                        // walk from "from" back up to "to", pushing each
                        // arc onto the front as we go and addFront take constant time
                        // amortized, so no separate reverse step needed.
                        cycle_out->clear();
                        cycle_out->addBack(a);
                        Node x = from;
                        while (x != to) {
                            cycle_out->addFront(parentArc[x]);
                            x = parent[x];
                        }
                    }
                    return true;
                }
                //  end check

                if (!inQueue[to]) {
                    queue.push_back(to);
                    inQueue[to] = true;
                }
            }
        }
    }

    if (scans_out) *scans_out = scans;
    return false;
}

} // namespace bfcf_detail

// ingle source.
template <typename GR, typename CostMap,
          typename Value = typename CostMap::Value>
bool bfcfNegativeCycle(
    const GR& g,
    const CostMap& cost,
    typename GR::Node source,
    long long* scans_out = 0,
    lemon::Path<GR>* cycle_out = 0)
{
    std::vector<typename GR::Node> roots(1, source);
    return bfcf_detail::bfcfNegativeCycleImpl<GR, CostMap, Value>(g, cost, roots, scans_out, cycle_out);
}

// multi source with a precomputed root list prefer this inside a loop
// over the same graph.
template <typename GR, typename CostMap,
          typename Value = typename CostMap::Value>
bool bfcfNegativeCycleRooted(
    const GR& g,
    const CostMap& cost,
    const std::vector<typename GR::Node>& roots,
    long long* scans_out = 0,
    lemon::Path<GR>* cycle_out = 0)
{
    return bfcf_detail::bfcfNegativeCycleImpl<GR, CostMap, Value>(g, cost, roots, scans_out, cycle_out);
}

// multi source: detect a any cycle
template <typename GR, typename CostMap,
          typename Value = typename CostMap::Value>
bool bfcfNegativeCycle(
    const GR& g,
    const CostMap& cost,
    long long* scans_out = 0,
    lemon::Path<GR>* cycle_out = 0)
{
    std::vector<typename GR::Node> roots;
    for (typename GR::NodeIt n(g); n != lemon::INVALID; ++n) roots.push_back(n);
    return bfcf_detail::bfcfNegativeCycleImpl<GR, CostMap, Value>(g, cost, roots, scans_out, cycle_out);
}
