/* scratch/backbone/backbone.cc — 25 節點 80 鏈路 + PyBind11 (新 API) */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-helper.h"
#include "ns3/ipv4-flow-classifier.h"
#include "ns3/packet-sink.h"
#include "ns3/queue.h"             
#include <pybind11/pybind11.h>              // ★ pybind
#include <algorithm>
#include <random>
#include <unordered_map>
#include <iostream>

namespace py = pybind11;
using namespace ns3;

/* ---------------- 全域參數 ---------------- */
static const uint32_t NUM_CORE  = 17;
static const uint32_t NUM_LINKS = 25;
static const char*    LINK_RATE = "10Gbps";
static const double   SIM_TIME  = 120.0;
static const uint16_t SINK_PORT = 9000;
static const uint32_t MAX_QUEUE_PKTS = 1000;

std::vector< Ptr<PointToPointNetDevice> > g_ptp;
std::unordered_map<uint32_t,uint32_t>     g_if2idx;   // ifIndex → g_ptp idx
std::vector<uint64_t>                     g_prevTx;   // 上一秒 TX bytes

/* ===== usage percentage of the link's maximum capacity ===== */
double
GetLinkUtil (Ptr<PointToPointNetDevice> dev)
{
  Ptr<QueueBase> qb = dev->GetQueue ()->GetObject<QueueBase> ();
  if (!qb) return 0.0;  // 取不到就 0
  uint64_t now  = qb->GetTotalDroppedBytes () + qb->GetTotalReceivedBytes ();
  uint32_t idx  = g_if2idx.at (dev->GetIfIndex ());
  uint64_t prev = g_prevTx[idx];
  g_prevTx[idx] = now;

  /* data transmission rate */
  double cap = 1.0;
  DataRateValue dataRate;
  dev->GetAttribute("DataRate", dataRate);
  cap = dataRate.Get().GetBitRate();
  return double(now - prev) * 8.0 / cap;          // bit/s ÷ capacity
}

/* ========== PyBind：讀取統計 ========== */
static py::list
PyGetLinkStats ()
{
  py::list L;
  for (auto dev : g_ptp)
    {
      double bufUtil  = double(dev->GetQueue()->GetNPackets()) / MAX_QUEUE_PKTS;
      double linkUtil = GetLinkUtil (dev);
      bool up = true;
      Ptr<ErrorModel> em;
      PointerValue ptr;
      dev->GetAttribute("ReceiveErrorModel", ptr);
      em = ptr.Get<ErrorModel>();
      if (em && DynamicCast<RateErrorModel>(em)) {
        DoubleValue rate;
        em->GetAttribute("ErrorRate", rate);
        up = (rate.Get() < 1.0); // If error rate is 100%, link is considered down
      }      
      L.append (py::make_tuple (bufUtil, linkUtil, up));
    }
  return L;
}

/* ========== PyBind：開 / 關鏈路 ========== */
static void
PySetLinks (py::list mask)
{
  for (size_t i = 0; i < mask.size(); i += 2)
  {
      bool wantUp = py::cast<bool>(mask[i]);
      for (size_t j = 0; j < 2 && i+j < g_ptp.size(); ++j){
        auto dev = g_ptp[i+j];
        Ptr<PointToPointChannel> ch = DynamicCast<PointToPointChannel>(dev->GetChannel());
        if (!ch) continue;
        bool isUp = true;
        Ptr<ErrorModel> em;
        PointerValue ptr;
        dev->GetAttribute("ReceiveErrorModel", ptr);
        em = ptr.Get<ErrorModel>();
        if (em && DynamicCast<RateErrorModel>(em)) {
          DoubleValue rate;
          em->GetAttribute("ErrorRate", rate);
          isUp = (rate.Get() < 1.0);
        }
        #if NS3_MAJOR_VERSION >= 40        // ns-3.40+ 有 SetDisable()
              if (wantUp != isUp)
                ch->SetDisable (!wantUp);  // 反向：Disable = !up
        #else                               // 舊版 fallback：100 % ErrorModel
              if (wantUp != isUp)
                {
                  static Ptr<RateErrorModel> em = CreateObject<RateErrorModel> ();
                  em->SetRate ( wantUp ? 0.0 : 1.0 );
                  dev->SetAttribute ("ReceiveErrorModel", PointerValue (em));
                }
        #endif
      } 
  }
}



/* ====================================================== */

extern "C"
py::list
BuildBackbone() 
{
  ns3::Ipv4AddressGenerator::Reset ();
  Time::SetResolution (Time::NS); 

  /* 1. 節點 + 協定 */
  NodeContainer nodes;  nodes.Create (NUM_CORE);
  InternetStackHelper{}.Install (nodes);
  Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(1024000));
  Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(1024000));
  Config::SetDefault("ns3::TcpSocketBase::MaxWindowSize", UintegerValue(65535));
  /* 2. 地址與隨機工具 */
  Ipv4AddressHelper addr; addr.SetBase ("10.0.0.0", "255.255.0.0");
  Ptr<UniformRandomVariable> delayRnd = CreateObject<UniformRandomVariable>();
  delayRnd->SetAttribute ("Min", DoubleValue (1));
  delayRnd->SetAttribute ("Max", DoubleValue (5));
  Ptr<UniformRandomVariable> rng = CreateObject<UniformRandomVariable>();

  std::vector<Ipv4Address> primaryAddr (NUM_CORE);
  std::vector<bool> hasPrimary (NUM_CORE, false);

  /* 3. 隨機選 80 條 (i,j) */
  std::vector<std::pair<uint32_t,uint32_t>> pairs;
  for (uint32_t i=0;i<NUM_CORE;++i)
    for (uint32_t j=i+1;j<NUM_CORE;++j)
      pairs.emplace_back(i,j);
  std::shuffle (pairs.begin(), pairs.end(),
                std::default_random_engine (rng->GetInteger (0, INT32_MAX)));
  pairs.resize (NUM_LINKS);

  /* 4. 建 P2P + 收集裝置 */
  g_ptp.reserve (NUM_LINKS*2);
  g_prevTx.assign(NUM_LINKS*2, 0);

  for (auto [u,v] : pairs)
    {
      PointToPointHelper p2p;
      p2p.SetDeviceAttribute ("DataRate", StringValue (LINK_RATE));
      std::ostringstream d; d<<delayRnd->GetValue()<<"ms";
      p2p.SetChannelAttribute("Delay", StringValue(d.str()));
      p2p.SetQueue ("ns3::DropTailQueue<Packet>", "MaxSize",
                    QueueSizeValue (QueueSize (std::to_string(MAX_QUEUE_PKTS)+"p")));

      auto devs = p2p.Install ( NodeContainer(nodes.Get(u), nodes.Get(v)) );

      /* 收集 NetDevice ↔ ifIndex */
      for (uint32_t k=0;k<2;++k)
        {
          auto dev = DynamicCast<PointToPointNetDevice>(devs.Get(k));
          g_if2idx[ dev->GetIfIndex() ] = g_ptp.size();
          g_ptp.push_back (dev);
        }

      /* IP 配置 */
      Ipv4InterfaceContainer ic = addr.Assign (devs);
      addr.NewNetwork ();
      if (!hasPrimary[u]) { primaryAddr[u]=ic.GetAddress(0); hasPrimary[u]=true; }
      if (!hasPrimary[v]) { primaryAddr[v]=ic.GetAddress(1); hasPrimary[v]=true; }
    }

  /* 5. 路由 + 應用 */
  Ipv4GlobalRoutingHelper::PopulateRoutingTables ();

  PacketSinkHelper sink ("ns3::TcpSocketFactory",
                         InetSocketAddress (Ipv4Address::GetAny(), SINK_PORT));
  auto sinkApps = sink.Install (nodes);
  sinkApps.Start (Seconds (0));
  sinkApps.Stop  (Seconds (SIM_TIME));
  
  // flow generation 
  const uint32_t FLOWS_PER_NODE = 3;
  Ptr<UniformRandomVariable> uni = CreateObject<UniformRandomVariable>(); uni->SetStream (1);

  DataRate linkDataRate = DataRate(LINK_RATE);
  double totalCapacity = linkDataRate.GetBitRate() * NUM_LINKS;

  Ptr<UniformRandomVariable> trafficRatio = CreateObject<UniformRandomVariable>();
  trafficRatio->SetAttribute("Min", DoubleValue(0.05));  // 5% of capacity
  trafficRatio->SetAttribute("Max", DoubleValue(0.25));  // 25% of capacity
  double targetTrafficRatio = trafficRatio->GetValue();
  double targetTrafficBps = totalCapacity * targetTrafficRatio;

  // Calculate per-flow data rate
  // Total flows: NUM_CORE * FLOWS_PER_NODE
  double totalFlows = NUM_CORE * FLOWS_PER_NODE;
  double baseFlowDataRate = targetTrafficBps / totalFlows;
  
  // Create RNG for flow variation (±50% of base rate)
  Ptr<UniformRandomVariable> flowVarRng = CreateObject<UniformRandomVariable>();
  flowVarRng->SetAttribute("Min", DoubleValue(0.97));  // 70% of base rate
  flowVarRng->SetAttribute("Max", DoubleValue(1.03));  // 130% of base rate
  
  double minDataRate = 5e6;  // Mbps minimum
  uint32_t baseFlowDataRateMbps = static_cast<uint32_t>(baseFlowDataRate / 1e6);
  baseFlowDataRateMbps = std::max(5u, baseFlowDataRateMbps);
  
  try {
  for (uint32_t s=0; s<NUM_CORE; ++s)
    for (uint32_t f=0; f<FLOWS_PER_NODE; ++f)
      {
        uint32_t d;  do { d=uni->GetInteger(0,NUM_CORE-1);} while(d==s);

        // Vary this flow's data rate around the base rate
        double flowVariation = flowVarRng->GetValue();
        uint32_t thisFlowDataRateMbps = 
          std::max(static_cast<uint32_t>(minDataRate/1e6), static_cast<uint32_t>(baseFlowDataRateMbps * flowVariation));
        
        // Convert to string format for ns-3
        std::ostringstream flowDataRateStr;
        flowDataRateStr << thisFlowDataRateMbps << "Mbps";
        std::string flowDataRate = flowDataRateStr.str();

        OnOffHelper on ("ns3::TcpSocketFactory", InetSocketAddress(primaryAddr[d],SINK_PORT));
        on.SetAttribute ("DataRate", StringValue(flowDataRate));
        on.SetAttribute("PacketSize", UintegerValue(1400));  // Ensure minimum packet size
        on.SetAttribute ("MaxBytes", UintegerValue(0));  // Unlimited bytes (prevents premature stops)
        // Add a more conservative random start time
        double st = 10.0 + uni->GetValue(0, 15); // Increase min start time to 2s and max to 25s
        auto app = on.Install (nodes.Get(s));
        app.Start(Seconds(st));
        app.Stop(Seconds(SIM_TIME-15));  // Stop a bit earlier to ensure clean shutdown
      }
  }
  catch (const std::exception& e) {
    std::cerr << "Error in flow generation: " << e.what() << std::endl;
  }

  // FlowMonitorHelper fm;  auto mon=fm.InstallAll();

  Simulator::Stop (Seconds (SIM_TIME));
  // mon->SerializeToXmlFile ("core25_80links.xml", true, true);
  py::list L;
  for (auto [u, v] : pairs)
    L.append (py::make_tuple (u, v));
  return L;
}

/* ========== PyBind：總接收流量 ========== */
static uint64_t
PyGetGlobalRx()
{
  uint64_t totalRx = 0;
  
  try {
    for (uint32_t i = 0; i < NUM_CORE; ++i)
    {
      if (i >= NodeList::GetNNodes())
        continue;  // Safety check to avoid crash
        
      Ptr<Node> node = NodeList::GetNode(i);
      if (!node)
        continue;  // Another safety check
        
      for (uint32_t j = 0; j < node->GetNApplications(); ++j)
      {
        Ptr<Application> app = node->GetApplication(j);
        if (!app)
          continue;
          
        Ptr<PacketSink> sink = DynamicCast<PacketSink>(app);
        if (sink)
        {
          totalRx += sink->GetTotalRx();
        }
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Error in PyGetGlobalRx: " << e.what() << std::endl;
  }
  
  return totalRx;
}

/* ========== PyBind：測量延遲 ========== */
static double
PyMeasureDelay()
{
  // Since we can't directly access socket RTT information through PacketSink,
  // we'll use queue occupancy and link utilization as a proxy for delay
  double totalDelay = 0.0;
  int linkCount = 0;
  
  for (auto dev : g_ptp)
  {
    // Get buffer occupancy
    double bufUtil = double(dev->GetQueue()->GetNPackets()) / MAX_QUEUE_PKTS;
    
    // Get link utilization
    double linkUtil = GetLinkUtil(dev);
    
    // Skip inactive links
    if (linkUtil < 0.01)  // Very low utilization, not meaningful for delay
      continue;
    
    // Little's Law: Delay = Queue Length / Arrival Rate
    // Normalize to milliseconds with a scaling factor
    double linkDelay = bufUtil * 100.0 / std::max(0.01, linkUtil);  // ms
    
    totalDelay += linkDelay;
    linkCount++;
  }
  
  // Average delay across all active links
  return (linkCount > 0) ? (totalDelay / linkCount) : 10.0;  // Default 10ms if no active links
}


/* ------------ 宣告 Py 模組 ------------ */
PYBIND11_MODULE(ns3_backbone_ctrl, m)
{
    /* your previous bindings … */
    m.def("get_link_stats", &PyGetLinkStats);
    m.def("set_links",      &PySetLinks);
    m.def("build",          &BuildBackbone);
    m.def("get_global_rx", &PyGetGlobalRx);
    m.def("measure_delay", &PyMeasureDelay);

    // ----------------------------------------------------------------
    // light-weight "core" helpers that use plain double seconds 
    // ----------------------------------------------------------------
    py::module_ core = m.def_submodule("core");
    core.def("stop", [](double s){ ns3::Simulator::Stop  (ns3::Seconds(s)); });
    core.def("run",              []{ ns3::Simulator::Run ();               });
    core.def("now",              []{ return ns3::Simulator::Now ().GetSeconds(); });
    core.def("schedule", [](double delay, py::function f){
        ns3::Simulator::Schedule(ns3::Seconds(delay), [f](){ f(); });
    });
}