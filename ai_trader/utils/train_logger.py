from stable_baselines3.common.callbacks import BaseCallback
import os, csv, time
import numpy as np


class TrainLoggerCallback(BaseCallback):
    """
    SB3 학습 로그를 CSV로 저장 (샘플링/로테이션 지원)
    - log_every: 몇 timesteps마다 한 번씩 기록
    
    - rotate_every_rows: 행 수가 임계치에 도달하면 새 파일로 넘어감 (train_log_1.csv, _2.csv ...)
    """

    def __init__(
        self,
        results_dir: str,
        checkpoint_every: int = 200_000,
        log_every: int = 2_000,
        rotate_every_rows: int = 200_000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.results_dir = results_dir
        self.checkpoint_every = checkpoint_every
        self.log_every = max(1, log_every)
        self.rotate_every_rows = max(10_000, rotate_every_rows)
        os.makedirs(self.results_dir, exist_ok=True)
        self.file_index = 0
        self.rows_written = 0
        self._start = time.time()
        self._open_new_file()

    def _open_new_file(self):
        # 첫 파일은 train_log.csv 로 유지, 이후는 train_log_1.csv, _2.csv ...
        if self.file_index == 0:
            self.csv_path = os.path.join(self.results_dir, "train_log.csv")
        else:
            self.csv_path = os.path.join(
                self.results_dir, f"train_log_{self.file_index}.csv"
            )
        self.f = open(self.csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(
            [
                "timesteps",
                "time_sec",
                "ep_rew_mean",
                "ep_len_mean",
                "loss_policy",
                "loss_value",
                "loss_ent",
            ]
        )
        self.rows_written = 0

    def _rotate_if_needed(self):
        if self.rows_written >= self.rotate_every_rows:
            self.f.close()
            self.file_index += 1
            self._open_new_file()

    def _on_step(self) -> bool:
        ts = self.num_timesteps
        if ts % self.log_every != 0 and ts != 1:
            if self.checkpoint_every and ts % self.checkpoint_every == 0:
                self.model.save(os.path.join(self.results_dir, f"ckpt_{ts}.zip"))
            return True

        logs = self.model.logger.name_to_value.copy()
        sec = time.time() - self._start

        # 기본 로거 값
        ep_rew = logs.get("rollout/ep_rew_mean", None)
        ep_len = logs.get("rollout/ep_len_mean", None)

        # ✅ fallback: ep_info_buffer에서 직접 평균 계산
        if (ep_rew is None or np.isnan(ep_rew)) and hasattr(
            self.model, "ep_info_buffer"
        ):
            buf = list(self.model.ep_info_buffer)
            if buf:
                ep_rew = float(np.mean([d.get("r", np.nan) for d in buf if "r" in d]))
                ep_len = float(np.mean([d.get("l", np.nan) for d in buf if "l" in d]))

        row = [
            ts,
            f"{sec:.1f}",
            ep_rew,
            ep_len,
            logs.get("train/policy_gradient_loss"),
            logs.get("train/value_loss"),
            logs.get("train/entropy_loss"),
        ]
        self.w.writerow(row)
        self.rows_written += 1
        self.f.flush()

        if self.checkpoint_every and ts % self.checkpoint_every == 0:
            self.model.save(os.path.join(self.results_dir, f"ckpt_{ts}.zip"))

        self._rotate_if_needed()
        return True

    def _on_training_end(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass
