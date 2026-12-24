"""Token layout of the semantic stream ("turn layout").

One chat turn per frame; the geometry query <camera> stays right after the frame's vision block, so the geometry
readout of a frame is the same token pattern as in the plain geometry layout:

    <|im_start|>system\\n{SYSTEM}<|im_end|>\\n
    per frame k:
      <|im_start|>user\\n [<{t}s>] <|vision_start|> <|image_pad|> x n_k <|vision_end|> <camera> [\\n{question}] <|im_end|>\\n
      <|im_start|>assistant\\n  STATE  [answer <|im_end|>] (Response)  |  <|im_end|> (Silence / Standby)   \\n

rep2 (semantic_cfg "stream_rep2"): the frame is a one-temporal-patch video, "<t seconds>" <|vision_start|>
<|video_pad|> x n_k <|vision_end|> <camera> (Qwen3-VL video format; replaces [<{t}s>]; t = frame index if no time).

STATE is one of three reserved vocabulary ids whose input embedding AND output row are the trainable 3 x H matrix
of semantic.loss.StateHead (the base embedding rows are never used). The state of frame k is predicted at the last
token of "<|im_start|>assistant\\n" (decision position); answer tokens and the closing <|im_end|> of a Response are
supervised with the LM head. Nothing after a Silence / Standby state is supervised (the runner appends it).
"""
from __future__ import annotations

SILENCE, STANDBY, RESPONSE = 0, 1, 2
STATE_NAMES = ("silence", "standby", "response")
# Unused rows of the Qwen3.5 vocabulary (added tokens end at 248076; 248319 = <camera>).
QWEN35_STATE_IDS = (248316, 248317, 248318)
STATE_INIT_WORDS = (" silence", " standby", " response")

SYSTEM_PROMPT = (
    "You are watching a live video stream, one frame per turn. After every frame, begin your reply with a state: "
    "Silence when no question is pending or the frame does not matter for it, Standby when a question is pending "
    "but you need to keep watching, Response when you can answer now, followed by the answer.")


class StreamLayout:
    def __init__(self, tokenizer, camera_token_id, image_token_id, vision_start_id, vision_end_id,
                 state_ids=QWEN35_STATE_IDS, system_prompt=SYSTEM_PROMPT, timestamp_fmt="<{:g}s>",
                 video_token_id=None, rep2=False):
        self.tok = tokenizer
        self.cam = int(camera_token_id)
        self.img = int(image_token_id)
        # rep2: frames as one-temporal-patch videos with their Qwen timestamp (semantic/stream_rep2.py)
        self.rep2 = bool(rep2)
        self.vid = None if video_token_id is None else int(video_token_id)
        if self.rep2 and self.vid is None:
            raise ValueError("StreamLayout(rep2=True) needs video_token_id")
        self.vs = int(vision_start_id)
        self.ve = int(vision_end_id)
        self.state_ids = tuple(int(x) for x in state_ids)
        if sorted(self.state_ids) != list(range(min(self.state_ids), min(self.state_ids) + 3)):
            raise ValueError(f"state ids must be 3 consecutive ids, got {self.state_ids}")
        self.state_lo = min(self.state_ids)
        self.im_start = int(tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.im_end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.nl = self.enc("\n")
        self.system_prompt = system_prompt
        self.timestamp_fmt = timestamp_fmt
        self.user_open = [self.im_start] + self.enc("user\n")
        self.turn_close = [self.im_end] + self.nl + [self.im_start] + self.enc("assistant\n")
        self.after_state = [self.im_end] + self.nl

    def enc(self, s):
        return list(self.tok.encode(s, add_special_tokens=False)) if s else []

    def system_ids(self, extra=None):
        text = self.system_prompt + (("\n" + extra) if extra else "")
        return [self.im_start] + self.enc("system\n" + text) + [self.im_end] + self.nl

    def video_ts(self, t):
        """Qwen3-VL timestamp of one video temporal patch (the processor's "<{t:.1f} seconds>")."""
        return self.enc(f"<{float(t):.1f} seconds>")

    def frame_block(self, n_img, t=None):
        if self.rep2:
            if t is None:
                raise ValueError("rep2 frame block needs its timestamp")
            return self.video_ts(t) + [self.vs] + [self.vid] * int(n_img) + [self.ve, self.cam]
        return [self.vs] + [self.img] * int(n_img) + [self.ve, self.cam]

    def user_turn(self, n_img, t=None, question=None, k=None):
        """ids of '<|im_start|>user ... <|im_start|>assistant\\n' for one frame (decision at the last id).
        rep2: the frame's Qwen timestamp is t, else the frame index k (the "<{t}s>" timestamp_fmt is not used)."""
        ids = list(self.user_open)
        if self.rep2:
            if t is None and k is None:
                raise ValueError("rep2 user turn needs the time t or the frame index k")
            ids += self.frame_block(n_img, t if t is not None else k)
        else:
            if t is not None and self.timestamp_fmt:
                ids += self.enc(self.timestamp_fmt.format(round(float(t), 1)))
            ids += self.frame_block(n_img)
        if question:
            ids += self.enc("\n" + question)
        ids += self.turn_close
        return ids

    def state_tail(self, state, answer=None):
        """ids after the decision position: STATE [answer <|im_end|>] \\n  (+ number of supervised answer ids)."""
        sid = self.state_ids[state]
        if state == RESPONSE:
            ans = self.enc(answer or "") + [self.im_end]
            return [sid] + ans + self.nl, len(ans)
        return [sid] + self.after_state, 0

    def build(self, n_imgs, states, times=None, questions=None, answers=None, system_extra=None,
              with_system=True):
        """Full training sequence. n_imgs[k] = visual tokens of frame k; states[k] in {0,1,2};
        questions / answers: {k: text} (answer only for Response frames).
        Returns dict(ids, dec_pos, dec_tgt, ans_pos, ans_tgt, cam_pos)."""
        questions = questions or {}
        answers = answers or {}
        ids = self.system_ids(system_extra) if with_system else []
        dec_pos, dec_tgt, ans_pos, ans_tgt, cam_pos = [], [], [], [], []
        for k, n in enumerate(n_imgs):
            u = self.user_turn(n, None if times is None else times[k], questions.get(k), k=k)
            base = len(ids)
            cam_pos.append(base + u.index(self.cam))
            ids += u
            dec_pos.append(len(ids) - 1)
            dec_tgt.append(int(states[k]))
            tail, n_ans = self.state_tail(states[k], answers.get(k))
            j = len(ids)                      # index of the state token
            ids += tail
            for i in range(n_ans):            # position j+i predicts token j+1+i
                ans_pos.append(j + i)
                ans_tgt.append(ids[j + 1 + i])
        return {"ids": ids, "dec_pos": dec_pos, "dec_tgt": dec_tgt, "ans_pos": ans_pos, "ans_tgt": ans_tgt,
                "cam_pos": cam_pos}

    def split_plain_blocks(self, ids):
        """Frame blocks [vs .. ve, cam] of a plain-layout (SceneReconCollator) sequence -> list of n_img."""
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if ids[i] == self.vs:
                j = i + 1
                while j < n and ids[j] == self.img:
                    j += 1
                if j + 1 >= n or ids[j] != self.ve or ids[j + 1] != self.cam:
                    raise ValueError(f"unexpected frame block at {i}: {ids[i:j + 2][-4:]}")
                out.append(j - i - 1)
                i = j + 2
            else:
                i += 1
        return out
