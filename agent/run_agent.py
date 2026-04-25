"""
run_agent.py — Launch the autonomous threat defense agent.
Usage:
  python agent/run_agent.py --mode simulate --data data/processed/test.pkl
  python agent/run_agent.py --mode live --log_dir /var/log/
"""
import argparse, pickle, torch
from dotenv import load_dotenv
from src.models import ThreatDetectionModel
from src.utils import get_logger, load_config
from agent.agent_core import ThreatDefenseAgent

load_dotenv()
logger = get_logger("run_agent")

CLASS_NAMES = [
    "BENIGN","DoS_Hulk","DoS_GoldenEye","DoS_Slowloris","DoS_Slowhttptest",
    "Heartbleed","FTP_Patator","SSH_Patator","WebAttack_BruteForce",
    "WebAttack_XSS","WebAttack_SQLi","Infiltration","Bot","PortScan","DDoS"
]
SEVERITY_MAP = {
    0:"low",1:"high",2:"high",3:"medium",4:"medium",5:"critical",
    6:"medium",7:"medium",8:"high",9:"high",10:"critical",
    11:"critical",12:"high",13:"medium",14:"critical"
}


def simulate(cfg, agent, data_path):
    with open(data_path, "rb") as f:
        X_seq, X_feat, y_true = pickle.load(f)

    device = torch.device("cpu")
    model_cfg = cfg["model"]
    model = ThreatDetectionModel(
        input_dim=model_cfg["input_dim"], lstm_hidden=model_cfg["lstm_hidden"],
        cnn_filters=model_cfg["cnn_filters"], fc_hidden=model_cfg["fc_hidden"],
        num_classes=15
    ).to(device)
    import os
    ckpt = os.path.join(cfg["logging"]["checkpoint_dir"], "best_model.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    logger.info(f"Running agent simulation on {len(y_true)} samples...")
    for i in range(min(100, len(y_true))):  # demo: first 100
        x_s = torch.tensor(X_seq[i:i+1])
        x_f = torch.tensor(X_feat[i:i+1])
        probs, pred = model.predict_proba(x_s, x_f)
        pred_cls = pred.item()
        if pred_cls == 0:
            continue  # skip benign

        confidence = probs[0, pred_cls].item()
        threat_type = CLASS_NAMES[pred_cls]
        severity = SEVERITY_MAP.get(pred_cls, "medium")
        source_ip = f"192.168.{(i % 255)}.{((i * 7) % 255)}"  # simulated IP

        logger.info(f"\n[Sample {i}] {threat_type} ({confidence:.0%}) from {source_ip}")
        result = agent.run(threat_type, confidence, source_ip, severity)
        logger.info(f"Agent decision: {result['policy'].action}")
        logger.info(f"Agent reasoning: {result['agent_output'][:200]}...")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simulate", "live"], default="simulate")
    parser.add_argument("--data", default="data/processed/test.pkl")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--agent_config", default="configs/agent_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent_cfg = load_config(args.agent_config)
    agent = ThreatDefenseAgent(agent_cfg)

    if args.mode == "simulate":
        simulate(cfg, agent, args.data)
    else:
        logger.info("Live mode: monitoring /var/log/ — press Ctrl+C to stop")
        # TODO: integrate with file watcher / Kafka consumer


if __name__ == "__main__":
    main()
