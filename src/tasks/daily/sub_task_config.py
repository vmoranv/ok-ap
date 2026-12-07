"""Sub-task parameters shared by every task that ``DailyFeature`` can wrap into the daily run.

A wrapped task declares ``sub_task_default_config`` (plus optional description and
control types) and reads its parameters through ``_sub_task_cfg`` so the daily host's
per-account overrides apply. Reads go through this method, never ``self.config``.
"""

from src.core.account_override_mixin import AccountOverrideMixin


class SubTaskConfigMixin:
    """Declare sub-task parameters and resolve them with account overrides.

    Subclasses set ``sub_task_config_name`` (must equal the class name, because the
    account-override store keys on it) and the ``sub_task_*`` declarations, then call
    ``init_sub_task_config()`` from ``__init__``.
    """

    # 账号覆盖存储挂的任务名；参数配置文件即 configs/<sub_task_config_name>.json，
    # 由框架加载进本实例的 self.config。
    sub_task_config_name: str = ""
    # 参数声明：{配置键: 默认值}。声明后：
    #   1. 本任务面板可编辑（init_sub_task_config 注册）
    #   2. 被日常执行时经 _sub_task_cfg 读取（多账号覆盖 → 自身配置 → 默认值）
    #   3. 「账号配置」页可按账号覆盖（account_config_tab 收集声明了参数的子任务）
    sub_task_default_config: dict = {}
    # 与 sub_task_default_config 同键的说明文案
    sub_task_config_description: dict = {}
    # 与 sub_task_default_config 同键的控件类型
    sub_task_config_type: dict = {}
    # 运行时由 DailyFeature 注入：宿主的账号覆盖查询 fn(config_name) -> dict。
    # 独立运行时为 None，参数直接读自身配置。
    _account_override_provider = None

    def init_sub_task_config(self):
        """把参数声明注册进本任务的 default_config / config_description / config_type。"""
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(self.sub_task_config_description)
        if self.sub_task_config_type:
            if not hasattr(self, "config_type") or self.config_type is None:
                self.config_type = {}
            self.config_type.update(self.sub_task_config_type)

    def _sub_task_cfg(self, key, default=None):
        """子任务参数取值。业务代码读参数一律走本方法，不要直接 self.config。

        解析顺序：
        1. 多账号覆盖：由 DailyFeature 注入的宿主查询（内部已判断
           任务运行中、多账户独立配置开启、已设置当前账号），命中时
           以自身配置值为基准做类型校正；
        2. 自身配置（框架已加载 configs/<任务名>.json），缺键回落默认值。
        """
        declared_default = self.sub_task_default_config.get(key, default)
        provider = self._account_override_provider
        if provider is not None:
            try:
                overrides = provider(self.sub_task_config_name) or {}
            except Exception:
                overrides = {}
            if key in overrides:
                base = self.config.get(key, declared_default)
                return AccountOverrideMixin._coerce_override_value(base, overrides.get(key))
        return self.config.get(key, declared_default)
