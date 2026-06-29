# AI绘画提示词生成智能体

一个智能的AI绘画提示词生成工具，支持多种AI绘画平台适配，能够根据用户需求自动生成专业级的绘画提示词。

## ✨ 核心功能

### 🎨 智能提示词生成
- 基于22个专业维度构建提示词
- 支持主体、风格、环境、光线、色彩、氛围、视角、景别等
- 自动优化和验证提示词质量

### 📱 多平台适配
支持20+主流AI绘画平台：
- **国际平台**: Midjourney、Stable Diffusion、DALL-E、Flux、Leonardo AI等
- **国内平台**: 即梦AI、豆包图像、可灵AI、通义万相、Nanobanana等
- 一键批量适配多个平台

### 🛒 智能载体识别
自动识别19种视觉载体类型：
- **电商类**: 电商海报KV、商品主图、详情页、Banner
- **社交媒体**: 微信公众号长图、朋友圈海报、小红书封面
- **印刷类**: 名片、传单、易拉宝
- **数字媒体**: 网站Banner、App启动页、视频封面

### 👤 人物/产品智能补充
- **人物场景**: 自动补充姿势、表情、拍摄视角
- **产品场景**: 自动补充摆放方式、拍摄角度
- **强制添加**: 视角和景别描述

### 🌍 多语言支持
- 默认中文输出
- 支持切换英文输出
- 中文友好，符合中文表达习惯

### 💾 历史记录管理
- 自动保存所有生成的提示词
- 支持按风格、主题筛选查询
- 方便复用和查看历史

## 🚀 快速开始

### 环境要求

- Python 3.10+
- PostgreSQL 数据库
- uv 包管理器

### 安装步骤

1. **克隆项目**
```bash
git clone https://github.com/你的用户名/ai-prompt-generator.git
cd ai-prompt-generator
```

2. **安装依赖**
```bash
uv sync
```

3. **配置环境变量**

创建 `.env` 文件：
```env
# 数据库配置
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password
POSTGRES_DB=your_db

# API配置（如果使用）
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=your_base_url
```

4. **初始化数据库**

数据库表会自动创建，包括：
- `prompt_history`: 提示词历史记录
- `user_preferences`: 用户偏好设置

### 运行Agent

```bash
python src/main.py
```

## 📖 使用示例

### 基础使用

```
用户：帮我生成一个电商海报的提示词，主题是夏季清凉促销
Agent：[自动生成中文提示词，包含产品摆放、视角、景别等]
```

### 指定平台适配

```
用户：帮我把刚才的提示词适配到Midjourney
Agent：[生成Midjourney格式，带--ar参数]
```

### 批量适配

```
用户：批量适配到即梦、豆包、Midjourney
Agent：[一次生成多个平台格式]
```

### 指定语言

```
用户：用英文输出刚才的提示词
Agent：[生成英文版本]
```

### 修改调整

```
用户：把风格改成更活泼的，视角改成俯拍
Agent：[调整后的提示词]
```

## 🛠️ 技术架构

### 核心组件

- **Agent框架**: LangChain + LangGraph
- **数据库**: PostgreSQL + SQLAlchemy
- **工具系统**: 自定义工具函数
- **记忆系统**: 滑动窗口消息管理

### 项目结构

```
.
├── src/
│   ├── agents/
│   │   └── agent.py          # Agent核心逻辑
│   ├── tools/
│   │   └── prompt_tools.py   # 提示词工具
│   ├── storage/
│   │   ├── database/         # 数据库连接
│   │   └── memory/           # 记忆系统
│   └── main.py               # 入口文件
├── config/
│   └── agent_llm_config.json # 模型配置
├── assets/                   # 资源文件
└── tests/                    # 测试文件
```

### 专业维度（22个）

1. **基础维度**: 结构、主题、风格、环境、构图、质量、载体
2. **摄影维度**: 视角、景别、色彩、氛围、材质、时间、季节、天气
3. **镜头维度**: 镜头类型、景深、动态、对比度、饱和度、后期风格

## 📊 支持的视觉载体（19种）

### 电商类（4种）
- 电商海报KV
- 商品主图
- 商品详情页
- Banner横幅

### 社交媒体类（6种）
- 微信公众号长图
- 朋友圈海报
- 小红书封面
- 微博配图
- Instagram帖子
- Instagram Story

### 印刷类（3种）
- 名片
- 传单/宣传单
- 易拉宝/展架

### 数字媒体类（4种）
- 网站Banner
- App启动页
- 视频封面
- 直播封面

### 其他（2种）
- 演示文稿幻灯片
- 信息图表

## 🔧 配置说明

### 模型配置

编辑 `config/agent_llm_config.json`：

```json
{
  "config": {
    "model": "your-model-name",
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 8000
  },
  "sp": "系统提示词...",
  "tools": ["工具列表"]
}
```

### 数据库配置

支持PostgreSQL数据库，通过环境变量配置连接信息。

## 📝 开发指南

### 添加新工具

在 `src/tools/` 目录下创建新的工具文件：

```python
from langchain.tools import tool

@tool
def your_tool(param: str) -> str:
    """工具描述"""
    return "结果"
```

### 扩展载体类型

在 `agent.py` 中的 `VISUAL_CARRIER_KNOWLEDGE` 字典中添加新的载体配置。

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- LangChain / LangGraph 团队
- 所有支持的AI绘画平台
- 开源社区

## 📮 联系方式

如有问题或建议，请通过GitHub Issues反馈。

---

**Made with ❤️ for AI Art Creators**
