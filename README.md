# 智能旅行助手 🌍✈️

基于LangGraph框架构建多智能体协作系统，集成高德地图API实现智能旅游行程规划。系统面向城市间旅游场景，整合景点检索、天气预判、酒店筛选，根据用户需求生成个性化的每日行程计划，并通过FastAPI提供RESTfuI服务。

技术栈：Python、FastAPI、LangChain/LangGraph、MCP、Pydantic

⚫ 设计并实现基于多Agent的系统架构，拆分为景点搜索、行程规划等角色，基于LangGraph构建可扩展的旅行规划工作流，并通过共享workflow状态实现跨阶段信息传递与协同决策；
⚫ 实现Agent与MCP的动态工具绑定，在系统启动时启动全局MCP服务并获取可用工具列表，通过LLM的工具绑定机制将工具注入Agent运行时，使Agent能异步调用外部工具并返回标准化结果，增强工具治理与可插拔性；
⚫ 利用FastAPI构建后端服务接口，整合高德地图MCP工具实现实时POI、路线与天气数据查询。
