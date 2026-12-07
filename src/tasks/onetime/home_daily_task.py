from __future__ import annotations

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.page import page_home, page_main
from src.icons import Icons
from src.image.frame_processes import local_contrast_map
from src.tasks.daily.sub_task_config import SubTaskConfigMixin


class HomeDailyTask(SubTaskConfigMixin, BaseGameTask):
    """家园每日任务：收菜 → 回主界面。

    独立运行；也可由 ``DailyFeature`` 包装后接入一键日常（日常不继承本类）。
    """

    sub_task_config_name = "HomeDailyTask"
    # 目前暂无参数；未来加参数时在这里填，例如 {"喂饭阈值": 100}。
    sub_task_default_config: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "家园每日"
        self.icon = Icons.Task
        self.description = "完成家园每日任务"
        # 注册子任务参数声明
        self.init_sub_task_config()

    def _find_levelup_popup(self, frame):
        """以经验条缎带的左折角识别升级弹窗，避开与收获页共用的变色徽章。"""
        name = self.get_feature_by_resolution(FeatureList.home_levelup_popup)
        templates = self.executor.feature_set
        feature = templates.get_feature_by_name(frame, name)
        if feature is None:
            return None
        return self.find_one(
            name,
            frame=frame,
            box=templates.get_box_by_name(frame, name).scale(1.5),
            template=local_contrast_map(feature.mat),
            frame_processor=local_contrast_map,
            threshold=0.70,
        )

    _CLAIM_FEATURES = (
        FeatureList.home_building_claim,
        FeatureList.home_ranch_claim,
    )

    def claim(self):
        if not self._find_levelup_popup(self.next_frame()):
            self.ui_ensure(page_home)

        claimed = set()
        pending_claim_since = None
        idle_since = None
        for frame in self.loop(10):
            if frame is None:
                idle_since = None
                continue

            if self._find_levelup_popup(frame):
                target = self.safe_box
                pending_claim_since = None
            elif target := self.find_one(FeatureList.home_claim_cross, frame=frame):
                pending_claim_since = None
            elif not self.find_one(FeatureList.home_kibo_manage, frame=frame):
                # 收获过场中可能还会出现升级弹窗，只在回到家园后计空闲时间。
                pending_claim_since = None
                idle_since = None
                continue
            else:
                now = self.active_time()
                if pending_claim_since is not None and now - pending_claim_since < 1:
                    if idle_since is None:
                        idle_since = now
                    continue
                pending_claim_since = None
                target = None
                for feature in self._CLAIM_FEATURES:
                    if feature in claimed:
                        continue
                    if target := self.find_one(feature, frame=frame):
                        claimed.add(feature)
                        pending_claim_since = now
                        break
                if not target:
                    if idle_since is None:
                        idle_since = now
                    elif now - idle_since >= 1:
                        return
                    continue

            self.click(target)
            self.sleep(0.1)
            idle_since = None

    def run_home_daily(self):
        """家园每日完整流程，独立运行与被日常执行共用。"""
        # 收菜
        self.claim()

        # 回主页面
        self.ui_ensure(page_main)

    def run(self):
        self.run_home_daily()
