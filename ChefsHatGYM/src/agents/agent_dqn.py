"""
agent_dqn.py  --  Chef's Hat  |  Reward Shaping Study
======================================================
Variant: Student ID mod 7 = 2 or 3  (Sparse / Delayed Reward)

Trains a Dueling Double-DQN under two reward conditions and
compares test performance against a random-agent baseline.

CLI
---
    python agents/agent_dqn.py --games 1000 --eval 200
    python agents/agent_dqn.py --games 500  --eval 100   
"""

import os, sys, logging, random, asyncio, argparse
from collections import deque
from datetime    import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"]  = ""

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Lambda, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber

from agents.base_agent   import BaseAgent
from agents.random_agent import RandomAgent
from rooms.room          import Room


# ── Config ────────────────────────────────────────────────────────────────────

N_STATES   = 34
N_ACTIONS  = 200
GAMMA      = 0.97
LR         = 3e-4
EPS_START  = 1.0
EPS_FLOOR  = 0.10
EPS_DECAY  = 0.999          
BATCH      = 64
BUF_SIZE   = 30_000
N_UPDATES  = 3              
TAU        = 0.01           
OUTPUT_DIR = "experiment_outputs"

FINISH_BONUS = {1: 10.0, 2: 2.0, 3: -1.0, 4: -3.0}


# ── Helper: centre-advantage normalisation ────────────────────────────────────

def _centre(a):
    return a - tf.reduce_mean(a, axis=1, keepdims=True)


# ── Agent ─────────────────────────────────────────────────────────────────────

class ChefsHatDQN(BaseAgent):
    """
    Dueling Double DQN for Chef's Hat.

    Observations are encoded as a 34-dim vector:
        [0:13]  hand rank histogram       (counts / 4)
        [13:26] board rank histogram      (counts / 4)
        [26:34] scalar game features

    Two reward modes
        terminal  -- learns only from match outcome
        dense     -- adds per-step shaping signal on top of terminal reward
    """

    def __init__(self, tag, mode, training, logdir,
                 run_remote=False, host="localhost", port=8765,
                 room_name="room", room_password="password"):

        super().__init__(tag, logdir, False,
                         run_remote, host, port, room_name, room_password)

        self.mode     = mode          
        self.training = training
        self.eps      = EPS_START if training else 0.0
        self.buf      = deque(maxlen=BUF_SIZE)

        # step-level memory
        self.s0 = self.a0 = self.m0 = self.h0 = None
        self.t  = 0    # steps this game
        self.np = 0    # passes this game

        # history
        self.finish_log = []   
        self.score_log  = []   
        self.loss_log   = []   

        # action space
        self.acts   = None
        self.act_id = {}

        os.makedirs(os.path.join(logdir, "ckpt"), exist_ok=True)

        self.q_net  = self._net()
        self.q_tgt  = self._net()
        self.q_tgt.set_weights(self.q_net.get_weights())

    # ── Network ───────────────────────────────────────────────────────────────

    def _net(self):
        x = inp = Input(shape=(N_STATES,))
        x = Dense(256, activation="relu")(x)
        x = Dense(128, activation="relu")(x)
        v = Dense(1)(Dense(64, activation="relu")(x))
        a = Dense(N_ACTIONS)(Dense(64, activation="relu")(x))
        a = Lambda(_centre)(a)
        m = Model(inp, Add()([v, a]))
        m.compile(loss=Huber(), optimizer=Adam(LR, clipnorm=1.0))
        return m

    # ── Observation → state vector ────────────────────────────────────────────

    def _obs2vec(self, obs):
        hand  = np.asarray(obs["hand"],  np.float32).flatten()
        board = np.asarray(obs["board"], np.float32).flatten()
        pv    = obs["possible_actions"]

        hh = np.bincount(hand.astype(int)  % 13, minlength=13).astype(np.float32) / 4
        bh = np.bincount(board.astype(int) % 13, minlength=13).astype(np.float32) / 4

        sc = np.array([
            len(hand)  / 17,
            len(board) / 17,
            min(len(pv) / 50, 1.0),
            float(any(str(a).lower() == "pass" for a in pv)),
            min(self.t  / 60, 1.0),
            self.np / max(self.t, 1),
            self.eps,
            0.0,
        ], np.float32)

        v = np.concatenate([hh, bh, sc])
        return v[:N_STATES].astype(np.float32)

    # ── Policy ────────────────────────────────────────────────────────────────

    def _choose(self, state, mask, valid):
        if self.training and np.random.rand() < self.eps:
            return int(np.random.choice(valid))
        q = self.q_net(state[None], training=False).numpy()[0]
        return int(np.argmax(np.where(mask, q, -np.inf)))

    # ── Shaping signal (dense mode only) ─────────────────────────────────────

    def _shape(self, act_str, h_before, h_after):
        r = -0.005
        if (h_before or 0) > (h_after or 0):
            r += 0.05 * ((h_before or 0) - (h_after or 0))
        if act_str.lower() == "pass":
            r -= 0.05
        return float(r)

    # ── Replay buffer ─────────────────────────────────────────────────────────

    def _store(self, *t):
        if self.training:
            self.buf.append(t)

    def _update(self):
        if not self.training or len(self.buf) < BATCH:
            return

        batch = random.sample(self.buf, BATCH)
        S  = np.array([b[0] for b in batch], np.float32)
        MN = np.array([b[5] for b in batch], np.float32)
        A  = np.array([b[2] for b in batch], np.int32)
        R  = np.array([b[3] for b in batch], np.float32)
        SN = np.array([b[4] for b in batch], np.float32)
        D  = np.array([b[6] for b in batch], np.float32)

        qn = self.q_net(SN, training=False).numpy()
        qt = self.q_tgt(SN, training=False).numpy()
        qc = self.q_net(S,  training=False).numpy()

        best = np.argmax(np.where(MN, qn, -np.inf), axis=1)
        td   = R + (1 - D) * GAMMA * qt[np.arange(BATCH), best]
        qc[np.arange(BATCH), A] = td

        h = self.q_net.fit(S, qc, epochs=1, verbose=0)
        self.loss_log.append(float(h.history["loss"][0]))

        self.q_tgt.set_weights([
            TAU * w + (1 - TAU) * t
            for w, t in zip(self.q_net.get_weights(), self.q_tgt.get_weights())
        ])

    def transfer_from(self, src):
        self.q_net.set_weights(src.q_net.get_weights())
        self.q_tgt.set_weights(src.q_tgt.get_weights())

    # ── Game interface ────────────────────────────────────────────────────────

    def update_game_start(self, info):
        if "actions" in info:
            self.acts   = list(info["actions"].values())
            self.act_id = {v: i for i, v in enumerate(self.acts)}

    def update_new_hand(self, _):
        self.s0 = self.a0 = self.m0 = self.h0 = None
        self.t  = 0
        self.np = 0

    def request_cards_to_exchange(self, p):
        return sorted(p["hand"])[-p["n"]:]

    def request_special_action(self, _):
        return True

    def request_action(self, obs):
        self.t += 1
        hand  = np.asarray(obs["hand"]).flatten()
        hsz   = len(hand)
        state = self._obs2vec(obs)

        valid   = list(obs["possible_actions"])
        idx     = [self.act_id[v] for v in valid]
        mask    = np.zeros(N_ACTIONS, np.float32)
        mask[idx] = 1.0

        act    = self._choose(state, mask, idx)
        astr   = self.acts[act]

        if str(astr).lower() == "pass":
            self.np += 1

        sr = self._shape(str(astr), self.h0, hsz) if self.mode == "dense" else 0.0

        if self.s0 is not None and self.training:
            self._store(self.s0, self.m0, self.a0, sr, state, mask, False)

        self.s0, self.a0, self.m0, self.h0 = state, act, mask, hsz
        return act

    def update_match_over(self, payload):
        order = payload.get("finishing_order", [])
        try:    place = order.index(self.name) + 1
        except: place = 4

        score = FINISH_BONUS.get(place, -3.0)
        self.finish_log.append(place)
        self.score_log.append(score)

        if self.s0 is not None and self.training:
            self._store(self.s0, self.m0, self.a0, score, self.s0, self.m0, True)

        for _ in range(N_UPDATES):
            self._update()

        if self.training and self.eps > EPS_FLOOR:
            self.eps *= EPS_DECAY


# ── Output helpers ────────────────────────────────────────────────────────────

def _wr(pos):
    return sum(p == 1 for p in pos) / max(len(pos), 1)

def _smooth(x, k=40):
    k = min(k, len(x))
    return np.convolve(x, np.ones(k)/k, "valid"), k


def _training_dashboard(agent, out, label):
    """4-panel training summary saved as training_summary.png"""
    os.makedirs(out, exist_ok=True)
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(f"{label}  —  Training Summary", fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Smoothed reward
    ax1 = fig.add_subplot(gs[0, 0])
    r   = np.array(agent.score_log)
    avg, k = _smooth(r)
    ax1.fill_between(range(len(r)), r, alpha=0.15, color="steelblue")
    ax1.plot(np.arange(k-1, len(r)), avg, color="steelblue", lw=2)
    ax1.axhline(0, color="k", lw=0.6, ls="--")
    ax1.set_title("Reward per game"); ax1.set_xlabel("Game"); ax1.set_ylabel("Reward")

    # 2. Rolling win rate (bar every 100 games)
    ax2   = fig.add_subplot(gs[0, 1])
    chunk = 100
    bins  = [agent.finish_log[i:i+chunk] for i in range(0, len(agent.finish_log), chunk)]
    wrs   = [_wr(b) for b in bins]
    cols  = ["#2ecc71" if w >= 0.25 else "#e74c3c" for w in wrs]
    ax2.bar(range(len(wrs)), wrs, color=cols, edgecolor="white", width=0.7)
    ax2.axhline(0.25, color="grey", ls="--", lw=1.2, label="random baseline")
    ax2.set_title(f"Win rate per {chunk} games")
    ax2.set_xlabel(f"Block (x{chunk})"); ax2.set_ylabel("Win rate"); ax2.legend()

    # 3. Finishing position histogram
    ax3 = fig.add_subplot(gs[1, 0])
    pos = np.array(agent.finish_log)
    ax3.hist(pos, bins=[0.5,1.5,2.5,3.5,4.5], color="#9b59b6",
             edgecolor="white", rwidth=0.7)
    ax3.set_xticks([1,2,3,4])
    ax3.set_title("Finishing position distribution")
    ax3.set_xlabel("Position (1=best)"); ax3.set_ylabel("Count")

    # 4. TD loss
    ax4 = fig.add_subplot(gs[1, 1])
    if agent.loss_log:
        ll      = np.array(agent.loss_log)
        lavg, k = _smooth(ll, 60)
        ax4.plot(ll, alpha=0.2, color="tomato")
        ax4.plot(np.arange(k-1, len(ll)), lavg, color="tomato", lw=2)
    ax4.set_title("TD loss"); ax4.set_xlabel("Update step"); ax4.set_ylabel("Loss")

    fig.savefig(os.path.join(out, "training_summary.png"), dpi=120)
    plt.close(fig)


def _eval_dashboard(pos_terminal, pos_dense, out):
    """3-panel evaluation comparison saved as eval_summary.png"""
    os.makedirs(out, exist_ok=True)
    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("Evaluation  —  Terminal vs Dense Reward", fontsize=13, fontweight="bold")
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

    def cumwr(pos):
        arr = np.array([1 if p==1 else 0 for p in pos], float)
        return np.cumsum(arr) / np.arange(1, len(arr)+1)

    # Cumulative win rate
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0.25, color="grey", ls="--", lw=1, label="random")
    ax1.plot(cumwr(pos_terminal), lw=2, color="#3498db", label="Terminal")
    ax1.plot(cumwr(pos_dense),    lw=2, color="#e67e22", label="Dense")
    ax1.set_title("Cumulative win rate"); ax1.set_xlabel("Eval game")
    ax1.set_ylabel("Win rate"); ax1.legend()

    # Bar: overall win rate
    ax2  = fig.add_subplot(gs[1])
    wrs  = [_wr(pos_terminal), _wr(pos_dense), 0.25]
    lbls = ["Terminal", "Dense", "Random"]
    clrs = ["#3498db", "#e67e22", "#95a5a6"]
    bars = ax2.bar(lbls, wrs, color=clrs, edgecolor="white", width=0.5)
    for bar, v in zip(bars, wrs):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax2.set_ylim(0, max(wrs) * 1.25)
    ax2.set_title("Overall win rate"); ax2.set_ylabel("Win rate")

    # Scatter: per-game finish positions
    ax3 = fig.add_subplot(gs[2])
    jitter = lambda n: np.random.uniform(-0.15, 0.15, n)
    ax3.scatter(np.ones(len(pos_terminal)) + jitter(len(pos_terminal)),
                pos_terminal, alpha=0.3, s=12, color="#3498db", label="Terminal")
    ax3.scatter(np.full(len(pos_dense), 2) + jitter(len(pos_dense)),
                pos_dense, alpha=0.3, s=12, color="#e67e22", label="Dense")
    ax3.set_xticks([1, 2]); ax3.set_xticklabels(["Terminal", "Dense"])
    ax3.invert_yaxis(); ax3.set_ylabel("Finish position (1=best)")
    ax3.set_title("Finish position spread"); ax3.legend(markerscale=2)

    fig.savefig(os.path.join(out, "eval_summary.png"), dpi=120)
    plt.close(fig)


# ── Experiment ────────────────────────────────────────────────────────────────

def _room(tag, n, folder):
    return Room(run_remote_room=False, room_name=tag, max_matches=n,
                output_folder=folder, save_game_dataset=False,
                save_logs_game=False, save_logs_room=False)

def _randoms(room):
    for i in range(3):
        room.connect_player(RandomAgent(
            name=f"Rnd{i}", log_directory=room.room_dir, verbose_log=False))

def _log_blocks(pos, label, n=100):
    print(f"\n  [{label}] win rate every {n} games:")
    for i in range(0, len(pos), n):
        b = pos[i:i+n]
        print(f"    {i+1:4d}-{i+len(b):4d}  {_wr(b):.3f}", flush=True)


def train_and_eval(mode_tag, mode_label, n_train, n_eval, run_dir):
    print(f"\n{'━'*52}")
    print(f"  {mode_label.upper()}  |  train={n_train}  eval={n_eval}")
    print(f"{'━'*52}", flush=True)

    tr_dir  = os.path.join(run_dir, mode_tag, "training")
    ev_dir  = os.path.join(run_dir, mode_tag, "evaluation")

    # training
    tr_room = _room(f"{mode_tag}_train", n_train, tr_dir)
    _randoms(tr_room)
    agent   = ChefsHatDQN("DQL", mode_tag, True, tr_room.room_dir)
    tr_room.connect_player(agent)
    asyncio.run(tr_room.run())

    _log_blocks(agent.finish_log, mode_label)
    print(f"  epsilon final : {agent.eps:.4f}", flush=True)
    _training_dashboard(agent, tr_room.room_dir, mode_label)

    # evaluation
    ev_room = _room(f"{mode_tag}_eval", n_eval, ev_dir)
    _randoms(ev_room)
    probe   = ChefsHatDQN("DQL", mode_tag, False, ev_room.room_dir)
    probe.transfer_from(agent)
    ev_room.connect_player(probe)
    asyncio.run(ev_room.run())

    wr = _wr(probe.finish_log)
    print(f"\n  {mode_label.upper()}  eval win rate = {wr:.3f}"
          f"  ({sum(p==1 for p in probe.finish_log)}/{n_eval})"
          , flush=True)

    return wr, probe.finish_log, agent.finish_log


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Chef's Hat reward shaping study")
    cli.add_argument("--games", type=int, default=1000,
                     help="Training games per condition  (default 1000)")
    cli.add_argument("--eval",  type=int, default=200,
                     help="Evaluation games per condition (default 200)")
    args = cli.parse_args()

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_DIR, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    wr_t, ev_t, _ = train_and_eval("terminal", "Terminal Reward",
                                    args.games, args.eval, run_dir)
    wr_d, ev_d, _ = train_and_eval("dense",    "Dense Reward",
                                    args.games, args.eval, run_dir)

    _eval_dashboard(ev_t, ev_d, run_dir)

    print(f"\n{'='*52}")
    print("  RESULTS")
    print(f"{'='*52}")
    print(f"  Terminal reward  : {wr_t:.3f} ")
    print(f"  Dense reward     : {wr_d:.3f} ")
    print(f"  Gain from shaping: {wr_d - wr_t:+.3f}")
    print(f"  Outputs saved to : {run_dir}/")
    print(f"{'='*52}")