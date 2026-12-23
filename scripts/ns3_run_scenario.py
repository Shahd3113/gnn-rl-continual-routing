"""Revision R2: run one exported scenario in ns-3 (external packet-level simulator) and write per-flow statistics.

Standalone: needs only the Python standard library and the official ns-3 Python bindings from PyPI
(``pip install ns3==3.44.post0``, which brings cppyy). It does not import the project, so it can run in its own
environment. The scenario JSON is written by ``scripts/rev_ns3_validate.py`` (``few.external.ns3_export``).

Mapping from the project's discrete-time model to ns-3 (fixed in docs/research/REVISION_PROTOCOL.md, R2):
* 1 tick = 1 ms. A data packet is 1000 bytes on the wire (970 B UDP payload + 8 UDP + 20 IPv4 + 2 PPP), so a
  link of capacity c packets/tick is a point-to-point link of c x 8 Mb/s (one packet = 1/c ms).
* Link latency L ticks = channel delay L ms. Buffer B packets = DropTail device queue of B packets; the
  traffic-control layer (default FqCoDel queue disc) is removed so the device FIFO is the only queue.
* Background traffic: one Poisson UDP flow per (s, d) pair with demand, rate = demand x scale packets/tick
  (x 1000 per second), routed on the project's static shortest path (the same routing the fast model's
  per-arc rates come from).
* Probes: one Poisson flow of small packets (80 B on the wire) per probe path, at ``probe_pps``; each probe flow
  has its own destination address, routed hop by hop on its own path with static host routes, so a shortest-path
  probe and a learned-policy probe for the same (s, d) can take different routes.
* Statistics: ns-3 FlowMonitor, from ``warmup_s`` to the end: received/lost packets and mean one-way delay.

    python scripts/ns3_run_scenario.py scenario.json out.json
"""
from __future__ import annotations

import json
import sys
import time

CPP = r"""
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"
#include "ns3/flow-monitor-module.h"
using namespace ns3;

class FewPoissonUdp : public Application {
 public:
  void Setup(Address peer, uint32_t size, double rate_pps, int64_t stream) {
    m_peer = peer; m_size = size;
    m_iat = CreateObject<ExponentialRandomVariable>();
    m_iat->SetAttribute("Mean", DoubleValue(1.0 / rate_pps));
    m_iat->SetStream(stream);
  }
 private:
  void StartApplication() override {
    m_sock = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    m_sock->Bind(); m_sock->Connect(m_peer); Next();
  }
  void StopApplication() override { Simulator::Cancel(m_ev); if (m_sock) m_sock->Close(); }
  void Next() { m_ev = Simulator::Schedule(Seconds(m_iat->GetValue()), &FewPoissonUdp::Send, this); }
  void Send() { m_sock->Send(Create<Packet>(m_size)); Next(); }
  Ptr<Socket> m_sock; Address m_peer; uint32_t m_size = 0; Ptr<ExponentialRandomVariable> m_iat; EventId m_ev;
};

void few_add_poisson(Ptr<Node> node, Ipv4Address dst, uint16_t port, uint32_t size, double rate_pps,
                     int64_t stream, double start, double stop) {
  Ptr<FewPoissonUdp> app = CreateObject<FewPoissonUdp>();
  app->Setup(InetSocketAddress(dst, port), size, rate_pps, stream);
  node->AddApplication(app);
  app->SetStartTime(Seconds(start)); app->SetStopTime(Seconds(stop));
}

void few_set_queue(Ptr<NetDevice> dev, uint32_t packets, std::string rate) {
  Ptr<PointToPointNetDevice> p = DynamicCast<PointToPointNetDevice>(dev);
  p->GetQueue()->SetMaxSize(QueueSize(std::to_string(packets) + "p"));
  p->SetDataRate(DataRate(rate));
}

void few_add_alias(Ptr<Node> node, Ipv4Address a) {
  Ptr<Ipv4> ip = node->GetObject<Ipv4>();
  ip->AddAddress(0, Ipv4InterfaceAddress(a, Ipv4Mask("255.255.255.255")));
}

void few_host_route(Ptr<Node> node, Ipv4Address dst, Ipv4Address nh, uint32_t ifindex) {
  Ipv4StaticRoutingHelper h;
  h.GetStaticRouting(node->GetObject<Ipv4>())->AddHostRouteTo(dst, nh, ifindex);
}

uint32_t few_ifindex(Ptr<NetDevice> dev) {
  return dev->GetNode()->GetObject<Ipv4>()->GetInterfaceForDevice(dev);
}

void few_sink(Ptr<Node> node, uint16_t port, double stop) {
  PacketSinkHelper s("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
  ApplicationContainer a = s.Install(node); a.Start(Seconds(0.0)); a.Stop(Seconds(stop));
}

std::string few_flow_stats(Ptr<FlowMonitor> mon, Ptr<FlowClassifier> cls) {
  Ptr<Ipv4FlowClassifier> c = DynamicCast<Ipv4FlowClassifier>(cls);
  std::ostringstream o; o << "[";
  bool first = true;
  for (auto& kv : mon->GetFlowStats()) {
    Ipv4FlowClassifier::FiveTuple t = c->FindFlow(kv.first);
    std::ostringstream d; t.destinationAddress.Print(d);
    if (!first) o << ","; first = false;
    o << "{\"dst\":\"" << d.str() << "\",\"tx\":" << kv.second.txPackets << ",\"rx\":" << kv.second.rxPackets
      << ",\"lost\":" << kv.second.lostPackets << ",\"delay_sum_s\":" << kv.second.delaySum.GetSeconds() << "}";
  }
  o << "]"; return o.str();
}
"""


def alias(i: int) -> str:
    return f"172.{16 + i // 65536}.{(i // 256) % 256}.{i % 256}"


def main(scn_path: str, out_path: str) -> None:
    t0 = time.time()
    scn = json.loads(open(scn_path).read())
    from ns import ns  # the official ns-3 bindings (PyPI package "ns3")
    ns.cppyy.cppdef(CPP)
    g = ns.cppyy.gbl
    ns.RngSeedManager.SetSeed(1 + int(scn["seed"]))
    ns.RngSeedManager.SetRun(1)
    n = int(scn["n"])
    nodes = ns.NodeContainer()
    nodes.Create(n)
    ns.InternetStackHelper().Install(nodes)
    arcs = {(int(u), int(v)): (int(c), int(lat), int(b)) for u, v, c, lat, b in scn["arcs"]}
    p2p = ns.PointToPointHelper()
    addr = ns.Ipv4AddressHelper()
    addr.SetBase(ns.Ipv4Address("10.0.0.0"), ns.Ipv4Mask("255.255.255.252"))
    tch = ns.TrafficControlHelper()
    link = {}            # (u, v) -> (ifindex on u, address of v on this link)
    mismatch = 0
    rate = lambda c: f"{8 * c}Mbps"
    for (u, v), (c, lat, b) in sorted(arcs.items()):
        if u > v and (v, u) in arcs:
            continue
        back = arcs.get((v, u), (c, lat, b))
        mismatch += int(back[1] != lat)
        p2p.SetChannelAttribute("Delay", ns.StringValue(f"{max(lat, back[1])}ms"))
        devs = p2p.Install(nodes.Get(u), nodes.Get(v))
        ifs = addr.Assign(devs)
        addr.NewNetwork()
        tch.Uninstall(devs)
        g.few_set_queue(devs.Get(0), b, rate(c))
        g.few_set_queue(devs.Get(1), back[2], rate(back[0]))
        link[(u, v)] = (g.few_ifindex(devs.Get(0)), ifs.GetAddress(1))
        link[(v, u)] = (g.few_ifindex(devs.Get(1)), ifs.GetAddress(0))
    stop = float(scn["warmup_s"]) + float(scn["measure_s"])
    data_payload, probe_payload = 970, 50
    ports = {}
    flow_of_alias = {}
    for i, f in enumerate(scn["flows"]):
        path = [int(x) for x in f["path"]]
        a = alias(i)
        dst_ip = ns.Ipv4Address(a)
        g.few_add_alias(nodes.Get(path[-1]), dst_ip)
        for u, v in zip(path[:-1], path[1:]):
            ifx, nh = link[(u, v)]
            g.few_host_route(nodes.Get(u), dst_ip, nh, ifx)
        port = 9 if f["kind"] == "bg" else 10
        if (path[-1], port) not in ports:
            g.few_sink(nodes.Get(path[-1]), port, stop + 1.0)
            ports[(path[-1], port)] = True
        size = data_payload if f["kind"] == "bg" else probe_payload
        g.few_add_poisson(nodes.Get(path[0]), dst_ip, port, size, float(f["rate_pps"]), i, 0.01, stop)
        flow_of_alias[a] = i
    fmh = ns.FlowMonitorHelper()
    mon = fmh.InstallAll()
    mon.SetAttribute("StartTime", ns.TimeValue(ns.Seconds(float(scn["warmup_s"]))))
    t_setup = time.time() - t0
    ns.Simulator.Stop(ns.Seconds(stop + 0.5))
    ns.Simulator.Run()
    rows = json.loads(str(g.few_flow_stats(mon, fmh.GetClassifier())))
    ns.Simulator.Destroy()
    out = []
    for r in rows:
        i = flow_of_alias.get(r["dst"])
        if i is None:
            continue
        f = scn["flows"][i]
        out.append({"flow": i, "kind": f["kind"], "probe": f.get("probe"), "tx": r["tx"], "rx": r["rx"],
                    "lost": r["lost"], "mean_delay_ms": 1e3 * r["delay_sum_s"] / r["rx"] if r["rx"] else None})
    res = {"scenario": scn.get("name"), "flows": out, "latency_mismatched_links": mismatch,
           "seconds_setup": round(t_setup, 1), "seconds_total": round(time.time() - t0, 1),
           "ns3_version": "3.44 (PyPI ns3)"}
    open(out_path, "w").write(json.dumps(res))
    print(f"ns-3 {scn.get('name')}: {len(out)} flows, setup {t_setup:.0f}s, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
