"""LLM服务模块"""

import os
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from backend.app.config import get_settings

# 全局LLM实例
_llm_instance: Optional[BaseChatModel] = None


def _get_setting(settings: Any, *names: str, default: Any = None) -> Any:
    """兼容不同Settings字段命名,优先读取settings,再使用环境变量默认值。"""
    for name in names:
        value = getattr(settings, name, None)
        if value not in (None, ""):
            return value
    return default


def _get_temperature(settings: Any) -> float:
    """读取温度参数,保持没有配置时的默认行为。"""
    value = _get_setting(
        settings,
        "temperature",
        "llm_temperature",
        "openai_temperature",
        default=os.getenv("OPENAI_TEMPERATURE", "0.7"),
    )
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.7


def get_llm() -> BaseChatModel:
    """
    获取LLM实例(单例模式)

    Returns:
        LangChain ChatModel实例
    """
    global _llm_instance

    if _llm_instance is None:
        settings = get_settings()

        # LangChain ChatOpenAI会自动兼容OPENAI_API_KEY等环境变量。
        # 这里额外读取项目Settings,以兼容原项目中的OPENAI_BASE_URL、OPENAI_MODEL等配置。
        model = _get_setting(
            settings,
            "openai_model",
            "llm_model",
            "model",
            "model_name",
            default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )
        api_key = _get_setting(
            settings,
            "openai_api_key",
            "api_key",
            default=os.getenv("OPENAI_API_KEY"),
        )
        base_url = _get_setting(
            settings,
            "openai_base_url",
            "base_url",
            default=os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE"),
        )

        llm_kwargs = {
            "model": model,
            "temperature": _get_temperature(settings),
        }
        if api_key:
            llm_kwargs["api_key"] = api_key
        if base_url:
            llm_kwargs["base_url"] = base_url

        _llm_instance = ChatOpenAI(**llm_kwargs)

        print("✅ LLM服务初始化成功")
        print("   提供商: LangChain ChatOpenAI")
        print(f"   模型: {model}")

    return _llm_instance


def reset_llm():
    """重置LLM实例(用于测试或重新配置)"""
    global _llm_instance
    _llm_instance = None
