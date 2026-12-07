from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from math import inf
from threading import Lock
from typing import TYPE_CHECKING, Any, NoReturn, overload

from ok import BaseScene, TaskDisabledException, WaitFailedException

from src.char import BASE_CHAR_NAME
from src.char.base_char import BaseChar
from src.combat.base_scheduler import BaseScheduler
from src.combat.combat_state import CombatOutcome, CombatResult, CombatState, SlotState
from src.combat.meta import META
from src.combat.registry import load_plan, selected_plan, validate_meta
from src.combat.team_manager import TeamManager, TeamSlot
from src.combat.team_manager import team_manager as default_team_manager
from src.core.scheduler_dispatch import dispatch_scheduler
from src.image.combat_hud import BossState, battle_visible
from src.image.team_portraits import SLOT_COUNT

if TYPE_CHECKING:
    import numpy as np

    from src.core.base_game_task import BaseGameTask


class CombatTeamError(ValueError):
    """识别到的队伍不满足战斗要求。"""


class NotInCombatException(Exception):
    """战斗结束，中断正在执行的动作。"""


class CharDeadException(NotInCombatException):
    """战斗因角色阵亡而中断。"""


class SwitchTimeoutException(NotInCombatException):
    """等待 HUD 确认切人超时。"""


class CombatScene(BaseScene):
    """可选的单帧检测缓存。共享执行器上的不同 Combat 各自缓存检测结果。"""

    def __init__(self) -> None:
        self.checked: set[Combat] = set()

    def reset(self) -> None:
        self.checked.clear()


class Combat:
    """管理一支队伍的战斗。默认在入战时读取所选方案，显式传入 meta 可固定打法。"""

    FREEZE_HISTORY_WINDOW = 60.0
    HUD_HIDE_TIMEOUT = 6.0
    COMBAT_EXIT_DELAY = 0.8

    def __init__(
        self,
        task: BaseGameTask,
        meta: dict[str, Any] | None = None,
        *,
        team_manager: TeamManager | None = None,
        detect_in_combat: Callable[[], bool] | None = None,
    ) -> None:
        self.task = task
        self.team_manager = team_manager if team_manager is not None else default_team_manager
        self._use_selected_plan = meta is None
        self._plan_modules = ExitStack()
        self.meta, self.char_overrides = validate_meta(META if meta is None else meta, self.team_manager.factory)
        self._scheduler: BaseScheduler | None = None
        self.frame_action: Callable[[], bool] | None = None
        self._dispatch_lock = Lock()
        self.state = CombatState()
        self.last_result: CombatResult | None = None
        self.chars: list[BaseChar] = []
        self._detector = detect_in_combat if detect_in_combat is not None else getattr(task, "detect_in_combat", None)
        self._last_battle_hud = -inf
        self._exit_check_since: float | None = None
        self.combat_end_condition: Callable[[], bool] | None = None
        self.sleep_check_interval = 0.4
        self.switch_char_time_out = 5.0
        self.switch_key_interval = 0.1
        self.switch_poll_interval = 0.1
        self.switch_cd = 1.0
        self.wait_combat_interval = 0.02

    @property
    def scheduler(self) -> BaseScheduler | None:
        """本场调度器，从开始调度到收尾结束期间可用。"""
        return self._scheduler

    def _create_scheduler(self) -> BaseScheduler:
        return dispatch_scheduler(self.meta["scheduler"](self), BaseScheduler, "combat", self, "Combat")

    def validate_team(self, slots: Sequence[TeamSlot]) -> None:
        """在实例化队员前检查实机队伍是否与元数据匹配。"""
        if len(slots) == SLOT_COUNT and all(slot.char_name == BASE_CHAR_NAME for slot in slots):
            raise CombatTeamError(
                self.task.tr("队伍中的三名角色均为「默认」，任务已停止。请在「角色管理」中截图并绑定至少一名角色后重试。")
            )
        recognized = set()
        for slot in slots:
            identity = slot.char_name if slot.char_name != BASE_CHAR_NAME else slot.template_id
            if identity is None:
                continue
            if identity in recognized:
                raise CombatTeamError(f"Duplicate character in detected team: {identity}")
            recognized.add(identity)
        missing = self.char_overrides.keys() - recognized
        if missing:
            raise CombatTeamError(f"Required character missing from detected team: {', '.join(sorted(missing))}")

    def _record_battle_hud(self) -> None:
        self._last_battle_hud = self.task.active_time()
        self._exit_check_since = self._last_battle_hud

    def detect_in_combat(self) -> bool:
        """场景可覆盖默认的委托倒计时与敌方血条判据。"""
        if self._detector is not None:
            return self._detector()
        frame = self.task.frame
        if battle_visible(frame):
            self._record_battle_hud()
            return True
        if not self.state.active:
            return False
        now = self.task.active_time()
        hud_visible, _, count = self.team_manager.team_state(frame)
        if not hud_visible or count < len(self.chars):
            # 演出中偶尔能读到单个槽位。始终从最后一次看到敌人计时，避免闪烁无限续期。
            self._exit_check_since = None
            return now - self._last_battle_hud < self.HUD_HIDE_TIMEOUT
        # 队伍可能先于首领血条恢复，演出时间不能算进正常画面的脱战确认时间。
        if self._exit_check_since is None:
            self._exit_check_since = now
        return now - self._exit_check_since < self.COMBAT_EXIT_DELAY

    def detect_enter_combat(self) -> bool:
        return self.detect_in_combat()

    def on_combat_check(self) -> bool:
        return True

    def is_char_dead(self) -> bool:
        return False

    def on_wait_combat_tick(self) -> None:
        """等待入战期间每帧触发，可用于索敌或移动。"""

    def acquire_target(self) -> np.ndarray:
        """大世界接敌时按一次中键索敌，返回镜头转向后的新帧。"""
        self.task.middle_click(name="acquire target", down_time=0.05, after_sleep=0.20)
        return self.task.next_frame()

    def send_switch_char_key(self, target: BaseChar) -> None:
        self.task.send_key(str(target.index + 1))

    def add_freeze_duration(self, start: float, duration: float = -1.0, freeze_time: float = 0.1) -> None:
        now = self.task.active_time()
        if duration < 0:
            duration = now - start
        if start >= 0 and duration > freeze_time:
            history = self.state.freeze_durations
            cutoff = now - self.FREEZE_HISTORY_WINDOW
            history[:] = [item for item in history if item[0] > cutoff]
            history.append((start, duration, freeze_time))

    def time_elapsed_accounting_for_freeze(self, start: float) -> float:
        if start < 0:
            return 10000.0
        frozen = sum(duration - freeze_time for since, duration, freeze_time in self.state.freeze_durations
                     if start < since)
        return max(0.0, self.task.active_time() - start - frozen)

    def on_switch_cooldown(self, char: BaseChar) -> bool:
        last = self.slot_state(char).last_switch_time
        return self.switch_cd > 0 and last >= 0 and self.time_elapsed_accounting_for_freeze(last) <= self.switch_cd

    def slot_state(self, char: BaseChar) -> SlotState:
        if not 0 <= char.index < len(self.chars) or self.chars[char.index] is not char:
            raise ValueError("Character is not in this combat's team")
        return self.state.slots[char.index]

    def record_perform(self, char: BaseChar) -> None:
        self.slot_state(char).last_perform = self.task.active_time()

    def allies_acted_since(self, char: BaseChar, since: float, *,
                          predicate: Callable[[BaseChar], bool] | None = None) -> bool:
        """所选队友是否都在 since 之后完成过行动。没有符合条件的队友时为真。"""
        self.slot_state(char)
        return all(ally.last_perform_end >= 0 and ally.last_perform_end > since for ally in self.chars
                   if ally is not char and (predicate is None or predicate(ally)))

    def load_chars(self) -> bool:
        """从同一帧识别队伍并初始化所有槽位，只在配队变化时报告角色名。"""
        frame = self.task.frame
        in_team, index, count = self.team_manager.team_state(frame)
        if not in_team or not 0 <= index < count <= SLOT_COUNT:
            return False
        if self._use_selected_plan:
            # Only import after detecting a fight. Keep the package alive for lazy imports in actions.
            self._plan_modules.close()
            try:
                meta = self._plan_modules.enter_context(load_plan(selected_plan()))
                self.meta, self.char_overrides = validate_meta(meta, self.team_manager.factory)
            except Exception as exc:
                self._plan_modules.close()
                raise CombatTeamError(self.task.tr("加载战斗方案失败。{error}").format(error=exc)) from exc
        previous = self.chars
        chars = self.team_manager.instantiate(self, frame, count, previous)
        now = self.task.active_time()
        self.chars = chars
        self.state.reset_team(count)
        self.state.end_reason = ""
        self.state.started_at = now
        self.state.set_current(index, now)
        self.state.read_hud(frame)
        if chars != previous:
            names = [self.task.tr(self.team_manager.factory.display_msgid(char.char_name)) for char in chars]
            self.task.info_set("Chars", ", ".join(names))
            for char in chars:
                self.task.log_info(f"loaded char[{char.index}]={char.char_name} conf={char.confidence:.2f}")
        return True

    def get_current_char(self) -> BaseChar | None:
        index = self.state.current_index
        return self.chars[index] if index is not None else None

    def has_char(self, char_cls: type[BaseChar] | str) -> BaseChar | None:
        for char in self.chars:
            if isinstance(char_cls, str):
                if char.char_name == char_cls:
                    return char
            elif isinstance(char, char_cls):
                return char
        return None

    @overload
    def require_char[T: BaseChar](self, char_cls: type[T]) -> T: ...

    @overload
    def require_char(self, char_cls: str) -> BaseChar: ...

    def require_char(self, char_cls: type[BaseChar] | str) -> BaseChar:
        """供调度器按类或稳定名取得实际槽位的队员。"""
        name = char_cls if isinstance(char_cls, str) else self.team_manager.factory.name_for_behavior(char_cls)
        matches = [char for char in self.chars if char.char_name == name]
        if not matches:
            raise CombatTeamError(f"Character missing from combat team: {name}")
        if len(matches) > 1:
            raise CombatTeamError(f"Character is ambiguous in combat team: {name}")
        char = matches[0]
        if isinstance(char_cls, type) and not isinstance(char, char_cls):
            raise CombatTeamError(f"{name} uses {char.name}, expected {char_cls.__name__}")
        return char

    def update_state(self, frame: np.ndarray | None = None) -> BaseChar | None:
        """从同一帧更新槽位、元素印记和首领状态。演出期间保留已确认的队员和印记。"""
        if frame is None:
            frame = self.task.frame
        in_team, index, count = self.team_manager.team_state(frame)
        if not in_team or count != len(self.chars) or not 0 <= index < count:
            self.state.boss = BossState()
            return None
        self.state.set_current(index, self.task.active_time())
        self.state.read_hud(frame)
        return self.chars[index]

    def handle_frame_action(self) -> bool:
        """调度器可以消费当前帧，在技能、普攻或切人之前插入优先动作。"""
        return self.state.active and self.frame_action is not None and self.frame_action()

    def _leave(self, reason: str) -> bool:
        self.state.active = False
        self.state.skip_combat_check = False
        self.state.end_reason = reason
        self.state.clear_hud()
        if isinstance(scene := self.task.scene, CombatScene):
            scene.checked.discard(self)
        return False

    def reset_combat_state(self, reason: str = "combat reset") -> None:
        self._leave(reason)
        self.chars = []
        self.state.reset_team(0)
        self._plan_modules.close()

    def _check_in_combat(self) -> bool:
        scene = self.task.scene
        if self.state.active:
            if isinstance(scene, CombatScene) and self in scene.checked:
                return True
            current = self.get_current_char()
            if current is None or not current.skip_combat_check():
                if not self.on_combat_check():
                    self.task.log_info("on_combat_check failed")
                    return self._leave("on_combat_check failed")
                if self.combat_end_condition is not None and self.combat_end_condition():
                    return self._leave("end condition reached")
                if not self.detect_in_combat():
                    return self._leave("combat ended")
        elif self.detect_enter_combat() and self.load_chars():
            self.state.active = True
        else:
            return False
        if isinstance(scene, CombatScene):
            scene.checked.add(self)
        return True

    def in_combat(self) -> bool:
        """检测入战或脱战，保护检测期间的框架 sleep 回调免于重入。"""
        previous = self.task.in_sleep_check
        self.task.in_sleep_check = True
        try:
            return self._check_in_combat()
        except (TaskDisabledException, NotInCombatException, NotImplementedError, CombatTeamError):
            raise
        except Exception as exc:
            self.task.logger.error("combat detection failed", exc)
            return self._leave("combat detection failed")
        finally:
            self.task.in_sleep_check = previous

    def check_combat(self) -> None:
        if self.state.active and not self.state.skip_combat_check and not self.in_combat():
            self.raise_not_in_combat(self.state.end_reason)

    def raise_not_in_combat(
        self, message: str, *, error_type: type[NotInCombatException] = NotInCombatException,
    ) -> NoReturn:
        self.task.logger.info(message)
        dead = self.is_char_dead()
        self._leave(message)
        if dead:
            raise CharDeadException(message)
        raise error_type(message)

    def sleep_check(self) -> None:
        """ok-script 在调用此守卫前已获取新帧。"""
        if self.state.active and not self.state.skip_combat_check:
            self.update_state()
            self.check_combat()
            self.handle_frame_action()

    def sleep(self, seconds: float, check_combat: bool = True) -> None:
        previous = self.state.skip_combat_check
        if not check_combat:
            self.state.skip_combat_check = True
        try:
            with self.task.use_sleep_check(self.sleep_check, self.sleep_check_interval):
                self.task.sleep(seconds)
        finally:
            self.state.skip_combat_check = previous

    def switch_to(self, target: BaseChar, post_action: Callable[[BaseChar], object] | None = None) -> BaseChar:
        """切到指定队员，等待 HUD 确认后再返回。调度器决定目标与后续动作。"""
        self.slot_state(target)
        current = self.get_current_char()
        last_send = -1.0
        remaining = self.switch_char_time_out
        visible_since = self.task.active_time()
        # 演出时无法切人，给界面恢复留出有上限的额外时间。
        for frame in self.task.loop(time_out=self.switch_char_time_out + self.HUD_HIDE_TIMEOUT, raise_if_time_out=False):
            observed = self.update_state(frame)
            now = self.task.active_time()
            if visible_since is not None:
                remaining -= now - visible_since
            visible_since = now if observed is not None else None
            if remaining <= 0 and observed is not target:
                break
            if self.handle_frame_action():
                self.check_combat()
                continue
            if observed is target:
                if post_action is not None:
                    post_action(target)
                return target
            self.check_combat()
            if observed is None:
                continue
            if target.wait_switch():
                self.sleep(self.switch_poll_interval)
                continue
            if last_send < 0 or now - last_send >= self.switch_key_interval:
                self.send_switch_char_key(target)
                last_send = now
        self.raise_not_in_combat(f"failed switch chars {current} -> {target}", error_type=SwitchTimeoutException)

    def wait_combat(self, time_out: float = 10.0, raise_if_not_found: bool = True) -> bool:
        for _ in self.task.loop(time_out=time_out, raise_if_time_out=False):
            if self.in_combat():
                return True
            self.on_wait_combat_tick()
            if self.wait_combat_interval > 0:
                self.task.sleep(self.wait_combat_interval)
        if raise_if_not_found:
            raise WaitFailedException("wait_combat timed out")
        return False

    def frames(self) -> Iterator[np.ndarray]:
        """每次调度前提供新帧及更新后的队伍状态，直到本场战斗结束。"""
        if not self.state.active:
            return
        for frame in self.task.loop(time_out=inf):
            self.update_state(frame)
            if not self.in_combat():
                if self.is_char_dead():
                    raise CharDeadException(self.state.end_reason)
                return
            if not self.handle_frame_action():
                yield frame
            if not self.state.active:
                return

    def combat_once(self, wait_combat_time: float = 0.0, raise_if_not_found: bool = True) -> bool:
        if not self._dispatch_lock.acquire(blocking=False):
            raise RuntimeError("combat_once is already running for this Combat")
        try:
            return self._dispatch_combat(wait_combat_time, raise_if_not_found)
        finally:
            self._scheduler = None
            self._plan_modules.close()
            self._dispatch_lock.release()

    def _dispatch_combat(self, wait_combat_time: float, raise_if_not_found: bool) -> bool:
        entered = False
        started_at = 0.0
        outcome = CombatOutcome.NOT_ENTERED
        reason = "wait_combat timed out" if wait_combat_time > 0 else "not in combat"
        try:
            try:
                with self.task.use_sleep_check(self.sleep_check, self.sleep_check_interval):
                    entered = (self.wait_combat(wait_combat_time, False) if wait_combat_time > 0 else self.in_combat())
                    if not entered:
                        if raise_if_not_found:
                            raise WaitFailedException(reason)
                        return False
                    started_at = self.state.started_at
                    self._scheduler = self._create_scheduler()
                    self._scheduler.run()
                    outcome = CombatOutcome.SCHEDULER_RETURNED if self.state.active else CombatOutcome.ENDED
                    reason = self.state.end_reason or "scheduler returned"
            except CharDeadException:
                raise
            except NotInCombatException as exc:
                reason = str(exc)
                outcome = CombatOutcome.SWITCH_TIMEOUT if isinstance(exc, SwitchTimeoutException) else CombatOutcome.ENDED
                self._leave(reason)
                self.task.logger.info(f"combat_once out of combat: {exc}")
            if entered:
                self.combat_end()
            return entered
        except TaskDisabledException:
            outcome, reason = CombatOutcome.TASK_DISABLED, "task disabled"
            self.reset_combat_state(reason)
            raise
        except CharDeadException as exc:
            outcome, reason = CombatOutcome.CHAR_DEAD, str(exc)
            self._leave(reason)
            self.state.reset_team(len(self.chars))
            raise
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            if entered or not isinstance(exc, WaitFailedException):
                outcome = CombatOutcome.INTERRUPTED
            if entered or self.state.active:
                self.reset_combat_state("combat interrupted")
            raise
        finally:
            duration = max(0.0, self.task.active_time() - started_at) if entered else 0.0
            self.last_result = CombatResult(entered, outcome, reason, duration)

    def combat_end(self) -> None:
        reason = self.state.end_reason or "combat ended"
        current = self.get_current_char()
        try:
            if current is not None:
                current.on_combat_end(self.chars)
        except TaskDisabledException:
            self.chars = []
            reason = "task disabled"
            raise
        finally:
            self._leave(reason)
            self.state.reset_team(len(self.chars))
            self._plan_modules.close()
