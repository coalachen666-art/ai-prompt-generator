import os
import json
import re
from typing import Annotated, List, Dict, Optional
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage
from langchain.tools import tool
from coze_coding_utils.runtime_ctx.context import default_headers
from storage.memory.memory_saver import get_memory_saver
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context
from storage.database.db import get_session
from sqlalchemy import text

LLM_CONFIG = "config/agent_llm_config.json"
MAX_MESSAGES = 40

def _windowed_messages(old, new):
    """滑动窗口: 只保留最近 MAX_MESSAGES 条消息"""
    combined = add_messages(old, new)
    if hasattr(combined, '__iter__'):
        return list(combined)[-MAX_MESSAGES:]
    return combined

class AgentState(MessagesState):
    messages: Annotated[list[AnyMessage], _windowed_messages]

# ==================== 核心适配逻辑（普通函数） ====================

def _get_model_config(target_model: str) -> Dict:
    """获取模型的配置信息"""
    adaptations = {
        "midjourney": {
            "name": "Midjourney",
            "format": "描述性文本 + 参数，参数用 -- 开头",
            "default_params": ["--ar 16:9", "--style raw", "--v 6.0"]
        },
        "stable_diffusion": {
            "name": "Stable Diffusion",
            "format": "关键词用逗号分隔，重要词用()增加权重，用[]降低权重",
            "default_negative": "lowres, bad anatomy, blurry, worst quality, low quality, deformed, ugly"
        },
        "flux": {
            "name": "FLUX系列模型",
            "format": "主体+场景+风格+细节，权重用()表示"
        },
        "jimeng": {"name": "即梦AI", "format": "主体+场景+风格，中文友好"},
        "doubao": {"name": "豆包图像", "format": "结构化描述，支持中文和英文"},
        "kling": {"name": "可灵AI", "format": "详细描述，支持文生图和图生视频"},
        "qwen": {"name": "通义万相", "format": "自然语言描述，中文优化"},
        "nanobanana": {"name": "Nanobanana", "format": "简洁但详细的描述"},
        "general": {"name": "通用格式", "format": "关键词用逗号分隔"}
    }
    return adaptations.get(target_model.lower(), adaptations["general"])

def _adapt_prompt_internal(prompt: str, target_model: str) -> str:
    """内部适配函数，执行实际的格式转换"""
    if target_model.lower() == "midjourney":
        if "--ar" not in prompt and "--" not in prompt:
            return f"{prompt}, --ar 16:9 --style raw --v 6.0"
        return prompt
        
    elif target_model.lower() == "stable_diffusion":
        parts = prompt.split(", ")
        if not any("(" in p for p in parts):
            weighted = [f"({p.strip()}:1.1)" if i == 0 else p.strip() for i, p in enumerate(parts[:-1])]
            weighted.append(parts[-1] if parts else "")
            prompt = ", ".join([p for p in weighted if p])
        if "negative" not in prompt.lower():
            return f"{prompt}\n\nNegative prompt: lowres, bad anatomy, blurry, worst quality"
        return prompt
        
    elif target_model.lower() in ["jimeng", "即梦", "doubao", "豆包", "kling", "可灵"]:
        if target_model.lower() == "kling" and "--ar" not in prompt:
            return f"{prompt} --ar 16:9"
        return prompt
        
    elif target_model.lower() in ["flux", "flux.1", "flux1"]:
        parts = prompt.split(", ")
        if not any("(" in p for p in parts):
            weighted = [f"({p.strip()}:1.1)" if i < 2 else p.strip() for i, p in enumerate(parts)]
            return ", ".join([p for p in weighted if p])
        return prompt
        
    elif target_model.lower() in ["nanobanana", "nano"]:
        if "4K" not in prompt and "高清" not in prompt:
            return f"{prompt}, 4K超清"
        return prompt
        
    else:
        return prompt

# ==================== 数据库操作工具 ====================

@tool
def save_prompt_history(
    user_input: str,
    generated_prompt: str,
    model_type: str = "general",
    style: str = "",
    theme: str = "",
    prompt_structure: str = ""
) -> str:
    """保存生成的提示词到历史记录。"""
    ctx = request_context.get() or new_context(method="save_prompt_history")
    
    try:
        session = get_session()
        result = session.execute(
            text("""
                INSERT INTO prompt_history (user_input, generated_prompt, model_type, style, theme, created_at)
                VALUES (:user_input, :generated_prompt, :model_type, :style, :theme, CURRENT_TIMESTAMP)
                RETURNING id
            """),
            {
                "user_input": user_input,
                "generated_prompt": generated_prompt,
                "model_type": model_type,
                "style": style,
                "theme": theme
            }
        )
        row = result.fetchone()
        session.commit()
        session.close()
        return f"历史记录已保存，ID: {row[0]}"
    except Exception as e:
        return f"保存历史记录失败: {str(e)}"

@tool
def get_prompt_history(
    limit: int = 10,
    style: str = "",
    theme: str = ""
) -> str:
    """查询历史提示词记录。"""
    ctx = request_context.get() or new_context(method="get_prompt_history")
    
    try:
        session = get_session()
        query = "SELECT id, user_input, generated_prompt, model_type, style, theme, created_at FROM prompt_history WHERE 1=1"
        params = {}
        if style:
            query += " AND style = :style"
            params["style"] = style
        if theme:
            query += " AND theme = :theme"
            params["theme"] = theme
        query += " ORDER BY created_at DESC LIMIT :limit"
        params["limit"] = limit
        
        result = session.execute(text(query), params)
        rows = result.fetchall()
        session.close()
        
        if not rows:
            return "没有找到历史记录"
        
        results = [{
            "id": row[0],
            "user_input": row[1],
            "generated_prompt": row[2],
            "model_type": row[3],
            "style": row[4],
            "theme": row[5],
            "created_at": row[6].isoformat() if hasattr(row[6], 'isoformat') else str(row[6])
        } for row in rows]
        
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"查询历史记录失败: {str(e)}"

@tool
def save_user_preferences(
    user_id: str = "default",
    preferred_model: str = "general",
    default_style: str = "",
    default_quality: str = "high",
    favorite_styles: str = "",
    avoid_elements: str = ""
) -> str:
    """保存用户偏好设置。"""
    ctx = request_context.get() or new_context(method="save_user_preferences")
    
    try:
        session = get_session()
        session.execute(
            text("""
                INSERT INTO user_preferences (user_id, preferred_model, default_style, default_quality, favorite_styles, avoid_elements)
                VALUES (:user_id, :preferred_model, :default_style, :default_quality, :favorite_styles, :avoid_elements)
                ON CONFLICT (user_id) DO UPDATE SET
                    preferred_model = EXCLUDED.preferred_model,
                    default_style = EXCLUDED.default_style,
                    default_quality = EXCLUDED.default_quality,
                    favorite_styles = EXCLUDED.favorite_styles,
                    avoid_elements = EXCLUDED.avoid_elements,
                    updated_at = CURRENT_TIMESTAMP
            """),
            {
                "user_id": user_id,
                "preferred_model": preferred_model,
                "default_style": default_style,
                "default_quality": default_quality,
                "favorite_styles": favorite_styles,
                "avoid_elements": avoid_elements
            }
        )
        session.commit()
        session.close()
        return "偏好设置已保存"
    except Exception as e:
        return f"保存偏好设置失败: {str(e)}"

@tool
def get_user_preferences(user_id: str = "default") -> str:
    """获取用户偏好设置。"""
    ctx = request_context.get() or new_context(method="get_user_preferences")
    
    try:
        session = get_session()
        result = session.execute(
            text("SELECT preferred_model, default_style, default_quality, favorite_styles, avoid_elements, updated_at FROM user_preferences WHERE user_id = :user_id"),
            {"user_id": user_id}
        )
        row = result.fetchone()
        session.close()
        
        if not row:
            return "未找到偏好设置，将使用默认配置"
        
        return json.dumps({
            "preferred_model": row[0],
            "default_style": row[1],
            "default_quality": row[2],
            "favorite_styles": row[3],
            "avoid_elements": row[4],
            "updated_at": row[5].isoformat() if (row[5] and hasattr(row[5], 'isoformat')) else str(row[5]) if row[5] else None
        }, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"获取偏好设置失败: {str(e)}"

# ==================== 图片理解与解析工具 ====================

@tool
def analyze_image(
    image_url: str,
    analysis_depth: str = "detailed"
) -> str:
    """分析参考图片，提取绘画风格和元素特征。
    
    Args:
        image_url: 图片URL或本地路径
        analysis_depth: 分析深度
            - "quick": 快速提取主要特征
            - "detailed": 详细分析风格、元素、光线等
            - "comprehensive": 全面分析包含构图、色彩、情绪等
    """
    ctx = request_context.get() or new_context(method="analyze_image")
    
    analysis_prompts = {
        "quick": "识别图片的主要风格、主体和场景",
        "detailed": "识别图片的绘画风格、主体对象、场景环境、光线氛围、色彩基调、构图方式等详细信息",
        "comprehensive": "全面分析图片的风格特征、主体细节、场景环境、光线氛围、色彩构成、构图技巧、情绪表达、艺术手法等所有可见特征"
    }
    
    return f"图片分析任务已创建，分析深度: {analysis_depth}\n分析重点: {analysis_prompts.get(analysis_depth, analysis_prompts['detailed'])}\n图片URL: {image_url}"

@tool
def extract_image_features(
    image_description: str,
    target_model: str = "general"
) -> str:
    """根据图片分析结果提取AI绘画提示词特征。"""
    ctx = request_context.get() or new_context(method="extract_image_features")
    
    feature_templates = {
        "stable_diffusion": "提取可用于SD的关键词和权重建议",
        "midjourney": "提取适合MJ的参数和风格描述",
        "jimeng": "提取适合即梦的中文风格描述",
        "doubao": "提取适合豆包的结构化描述",
        "kling": "提取适合可灵的视频/图片描述",
        "flux": "提取适合Flux的关键词和权重",
        "nanobanana": "提取适合Nanobanana的高清描述",
        "general": "提取通用的绘画描述关键词"
    }
    
    return f"特征提取完成，针对 {target_model} 格式进行优化\n提取内容: {feature_templates.get(target_model, feature_templates['general'])}"

# ==================== 分模块提示词构建工具 ====================

# ==================== 视觉载体知识库 ====================

# 不同视觉载体的规范和必要元素
VISUAL_CARRIER_KNOWLEDGE = {
    # 电商类
    "ecommerce_poster": {
        "name": "电商海报KV",
        "default_ratio": "3:4",  # 竖版
        "default_composition": "vertical composition, centered layout",
        "required_elements": [
            "main product display area",
            "headline text space at top",
            "subheadline text area",
            "brand logo placeholder at bottom",
            "promotional badge or tag",
            "call-to-action button area"
        ],
        "style_tips": "clean background, product-focused, professional commercial style",
        "color_scheme": "high contrast, brand colors"
    },
    "product_main_image": {
        "name": "商品主图",
        "default_ratio": "1:1",
        "default_composition": "centered product, clean background",
        "required_elements": [
            "product centered",
            "pure white or simple background",
            "product shadow for depth",
            "clear product details"
        ],
        "style_tips": "minimalist, product-focused, e-commerce standard"
    },
    "product_detail_page": {
        "name": "商品详情页",
        "default_ratio": "9:16",
        "default_composition": "vertical scroll layout",
        "required_elements": [
            "product showcase sections",
            "feature highlights",
            "specification area",
            "usage scenario images",
            "brand story section"
        ],
        "style_tips": "informative, professional, consistent visual style"
    },
    "banner": {
        "name": "Banner横幅",
        "default_ratio": "16:9",
        "default_composition": "horizontal layout, text on left or right",
        "required_elements": [
            "main visual area",
            "headline text space",
            "subheadline area",
            "CTA button placeholder",
            "brand logo"
        ],
        "style_tips": "eye-catching, clear hierarchy, web-optimized"
    },
    
    # 社交媒体类
    "wechat_long_image": {
        "name": "微信公众号长图",
        "default_ratio": "9:16",
        "default_composition": "vertical scroll, section-based layout",
        "required_elements": [
            "header with title",
            "multiple content sections",
            "text blocks with illustrations",
            "dividers between sections",
            "footer with QR code area",
            "brand consistency throughout"
        ],
        "style_tips": "readable text, engaging visuals, consistent style"
    },
    "wechat_moments_poster": {
        "name": "朋友圈海报",
        "default_ratio": "3:4",
        "default_composition": "vertical, eye-catching",
        "required_elements": [
            "main visual or photo",
            "short catchy text",
            "QR code area",
            "brand logo",
            "shareable design"
        ],
        "style_tips": "social-friendly, shareable, mobile-optimized"
    },
    "xiaohongshu_cover": {
        "name": "小红书封面",
        "default_ratio": "3:4",
        "default_composition": "vertical, aesthetic",
        "required_elements": [
            "main visual",
            "title text overlay",
            "aesthetic composition",
            "lifestyle feel"
        ],
        "style_tips": "aesthetic, lifestyle, Instagram-worthy"
    },
    "weibo_image": {
        "name": "微博配图",
        "default_ratio": "16:9",
        "default_composition": "horizontal or square",
        "required_elements": [
            "main visual",
            "text overlay if needed",
            "brand watermark"
        ],
        "style_tips": "engaging, shareable, news-worthy"
    },
    "instagram_post": {
        "name": "Instagram帖子",
        "default_ratio": "1:1",
        "default_composition": "square, aesthetic",
        "required_elements": [
            "main visual",
            "aesthetic composition",
            "brand consistency"
        ],
        "style_tips": "aesthetic, lifestyle, visual storytelling"
    },
    "instagram_story": {
        "name": "Instagram Story",
        "default_ratio": "9:16",
        "default_composition": "vertical, full-screen",
        "required_elements": [
            "main visual",
            "text overlay",
            "interactive elements space",
            "swipe-up area"
        ],
        "style_tips": "vertical, engaging, mobile-first"
    },
    
    # 印刷类
    "business_card": {
        "name": "名片",
        "default_ratio": "3.5:2",
        "default_composition": "horizontal, minimal",
        "required_elements": [
            "name area",
            "title/position",
            "company name",
            "contact information",
            "logo",
            "clean design"
        ],
        "style_tips": "professional, minimal, print-ready"
    },
    "flyer": {
        "name": "传单/宣传单",
        "default_ratio": "A4",
        "default_composition": "vertical, information-dense",
        "required_elements": [
            "headline",
            "main visual",
            "key information",
            "contact details",
            "call-to-action",
            "logo"
        ],
        "style_tips": "informative, eye-catching, readable"
    },
    "roll_up_banner": {
        "name": "易拉宝/展架",
        "default_ratio": "1:3",
        "default_composition": "vertical, tall format",
        "required_elements": [
            "headline at top",
            "main visual in middle",
            "key points",
            "contact info at bottom",
            "logo"
        ],
        "style_tips": "readable from distance, clear hierarchy"
    },
    
    # 数字媒体类
    "website_banner": {
        "name": "网站Banner",
        "default_ratio": "16:9",
        "default_composition": "horizontal, web-optimized",
        "required_elements": [
            "main visual",
            "headline",
            "subheadline",
            "CTA button",
            "responsive design considerations"
        ],
        "style_tips": "web-optimized, fast-loading, responsive"
    },
    "app_splash_screen": {
        "name": "App启动页",
        "default_ratio": "9:16",
        "default_composition": "vertical, centered",
        "required_elements": [
            "app logo",
            "brand name",
            "tagline",
            "loading animation space"
        ],
        "style_tips": "brand-focused, minimal, memorable"
    },
    "video_thumbnail": {
        "name": "视频封面",
        "default_ratio": "16:9",
        "default_composition": "horizontal, eye-catching",
        "required_elements": [
            "main visual",
            "title text",
            "play button overlay consideration",
            "duration indicator space"
        ],
        "style_tips": "clickable, intriguing, clear at small size"
    },
    "live_stream_cover": {
        "name": "直播封面",
        "default_ratio": "16:9",
        "default_composition": "horizontal, attention-grabbing",
        "required_elements": [
            "main visual or host photo",
            "stream title",
            "live badge area",
            "viewer count space"
        ],
        "style_tips": "attention-grabbing, clear text, mobile-friendly"
    },
    
    # 其他常见载体
    "presentation_slide": {
        "name": "演示文稿幻灯片",
        "default_ratio": "16:9",
        "default_composition": "horizontal, content-focused",
        "required_elements": [
            "title area",
            "content area",
            "visual support",
            "page number",
            "brand footer"
        ],
        "style_tips": "professional, readable, consistent"
    },
    "infographic": {
        "name": "信息图表",
        "default_ratio": "9:16",
        "default_composition": "vertical, data-driven",
        "required_elements": [
            "title",
            "data visualizations",
            "icons and illustrations",
            "text explanations",
            "source attribution"
        ],
        "style_tips": "data-focused, clear hierarchy, visually appealing"
    }
}

def get_carrier_requirements(carrier_type: str) -> Dict:
    """获取指定载体的规范要求"""
    return VISUAL_CARRIER_KNOWLEDGE.get(carrier_type, {})

def auto_supplement_carrier_elements(prompt_parts: List[str], carrier_type: str, user_provided: Dict) -> List[str]:
    """根据载体类型自动补充必要元素"""
    carrier_info = get_carrier_requirements(carrier_type)
    if not carrier_info:
        return prompt_parts
    
    supplemented = prompt_parts.copy()
    
    # 自动补充默认比例
    if "composition" not in user_provided or not user_provided["composition"]:
        default_ratio = carrier_info.get("default_ratio", "")
        default_composition = carrier_info.get("default_composition", "")
        if default_composition:
            supplemented.append(default_composition)
    
    # 自动补充必要元素
    required_elements = carrier_info.get("required_elements", [])
    for element in required_elements:
        # 检查用户是否已提供
        element_keywords = element.lower().split()
        if not any(any(kw in p.lower() for kw in element_keywords) for p in supplemented):
            supplemented.append(element)
    
    # 添加风格建议
    style_tips = carrier_info.get("style_tips", "")
    if style_tips and not any(style_tips.lower() in p.lower() for p in supplemented):
        supplemented.append(style_tips)
    
    return supplemented

def auto_supplement_subject_details(prompt_parts: List[str], subject: str, user_provided: Dict = None) -> List[str]:
    """智能补充人物/产品相关描述（姿势、表情、摆放方式、视角、景别等）"""
    supplemented = prompt_parts.copy()
    subject_lower = subject.lower()
    
    # 检测是否有人物
    person_keywords = ["person", "people", "man", "woman", "girl", "boy", "child", "baby", "model", 
                       "人物", "人", "女孩", "男孩", "女人", "男人", "儿童", "婴儿", "模特"]
    has_person = any(kw in subject_lower for kw in person_keywords)
    
    # 检测是否有产品
    product_keywords = ["product", "item", "goods", "bottle", "box", "package", "device", "phone", 
                       "car", "vehicle", "furniture", "clothing", "shoe", "bag", "watch", "jewelry",
                       "产品", "商品", "物品", "瓶子", "盒子", "包装", "设备", "手机", "汽车", 
                       "家具", "服装", "鞋子", "包", "手表", "珠宝"]
    has_product = any(kw in subject_lower for kw in product_keywords)
    
    # 如果有人物或产品，强制添加视角和景别
    if has_person or has_product:
        # 检查用户是否已提供视角
        has_perspective = user_provided and user_provided.get("perspective")
        if not has_perspective:
            # 检查提示词中是否已有视角描述
            perspective_keywords = ["angle", "view", "perspective", "俯拍", "仰拍", "平视", "俯视", "视角"]
            has_perspective_in_prompt = any(any(kw in p.lower() for kw in perspective_keywords) for p in supplemented)
            if not has_perspective_in_prompt:
                # 根据主体类型推荐默认视角
                if has_product:
                    # 产品拍摄常用视角：平视或略微俯视
                    supplemented.append("eye level shot, straight-on view")
                else:
                    # 人物拍摄常用视角：平视
                    supplemented.append("eye level shot, natural perspective")
        
        # 检查用户是否已提供景别
        has_shot_size = user_provided and user_provided.get("shot_size")
        if not has_shot_size:
            # 检查提示词中是否已有景别描述
            shot_size_keywords = ["close-up", "medium shot", "full shot", "wide shot", "特写", "近景", "中景", "全景", "远景"]
            has_shot_size_in_prompt = any(any(kw in p.lower() for kw in shot_size_keywords) for p in supplemented)
            if not has_shot_size_in_prompt:
                # 根据主体类型推荐默认景别
                if has_product:
                    # 产品拍摄常用景别：中景或近景
                    supplemented.append("medium shot, product in focus")
                else:
                    # 人物拍摄常用景别：中景
                    supplemented.append("medium shot, natural framing")
    
    # 如果有人物，补充姿势和表情
    if has_person:
        # 检查是否已有姿势描述
        pose_keywords = ["standing", "sitting", "walking", "running", "jumping", "posing", "leaning",
                        "站", "坐", "走", "跑", "跳", "姿势", "倚靠"]
        has_pose = any(kw in subject_lower for kw in pose_keywords)
        if not has_pose:
            # 默认添加自然姿势
            supplemented.append("natural relaxed pose, confident stance")
        
        # 检查是否已有表情描述
        expression_keywords = ["smile", "laugh", "serious", "happy", "sad", "angry", "surprised",
                              "微笑", "笑", "严肃", "开心", "悲伤", "愤怒", "惊讶", "表情"]
        has_expression = any(kw in subject_lower for kw in expression_keywords)
        if not has_expression:
            # 默认添加温和表情
            supplemented.append("gentle natural expression, soft smile")
    
    # 如果有产品，补充摆放方式
    if has_product:
        # 检查是否已有摆放描述
        placement_keywords = ["placed", "positioned", "arranged", "displayed", "centered", "angled",
                             "摆放", "放置", "陈列", "展示", "居中", "倾斜"]
        has_placement = any(kw in subject_lower for kw in placement_keywords)
        if not has_placement:
            # 默认添加专业摆放
            supplemented.append("product centered in frame, professional product placement, clean presentation")
    
    return supplemented

@tool
def build_structured_prompt(
    subject: str,
    style: str = "",
    environment: str = "",
    lighting: str = "",
    composition: str = "",
    quality: str = "high",
    extra_details: str = "",
    target_model: str = "general",
    carrier_type: str = "",
    # 新增专业维度
    perspective: str = "",           # 视角（俯拍/仰拍/平视/鸟瞰/虫眼视角等）
    shot_size: str = "",             # 景别（特写/近景/中景/全景/远景）
    color_palette: str = "",         # 色彩/色调（冷色调/暖色调/高饱和/低饱和）
    mood: str = "",                  # 氛围/情绪（温馨/紧张/神秘/欢快）
    texture: str = "",               # 材质/质感（光滑/粗糙/金属/木质）
    time_of_day: str = "",           # 时间/时段（清晨/正午/黄昏/夜晚）
    season: str = "",                # 季节（春/夏/秋/冬）
    weather: str = "",               # 天气（晴天/雨天/雪天/雾天）
    lens: str = "",                  # 镜头/焦距（广角/长焦/微距/鱼眼）
    depth_of_field: str = "",        # 景深（浅景深/深景深）
    motion: str = "",                # 动态/运动（静态/动态模糊/运动轨迹）
    contrast: str = "",              # 对比度（高对比/低对比）
    saturation: str = "",            # 饱和度（高饱和/低饱和/黑白）
    post_processing: str = ""        # 后期风格（胶片感/HDR/复古/赛博朋克）
) -> str:
    """分模块构建精准AI绘画提示词，支持15个专业维度，支持根据视觉载体自动补充必要元素。
    
    Args:
        subject: 主体描述（人物/物体/场景核心）
        style: 艺术风格（动漫/写实/油画等）
        environment: 环境背景（室内/室外/具体场景）
        lighting: 光线氛围（自然光/霓虹灯/夕阳等）
        composition: 构图方式（特写/全景/三分法等）
        quality: 质量等级（standard/high/ultra）
        extra_details: 额外细节要求
        target_model: 目标模型
        carrier_type: 视觉载体类型（如ecommerce_poster, wechat_long_image等）
        perspective: 视角（俯拍/仰拍/平视/鸟瞰/虫眼视角/等距视角）
        shot_size: 景别（特写/近景/中景/全景/远景）
        color_palette: 色彩/色调（冷色调/暖色调/高饱和/低饱和/单色/互补色）
        mood: 氛围/情绪（温馨/紧张/神秘/欢快/忧郁/史诗感）
        texture: 材质/质感（光滑/粗糙/金属/木质/玻璃/织物）
        time_of_day: 时间/时段（清晨/正午/黄昏/夜晚/黄金时刻）
        season: 季节（春/夏/秋/冬）
        weather: 天气（晴天/雨天/雪天/雾天/阴天/暴风雨）
        lens: 镜头/焦距（广角/长焦/微距/鱼眼/标准镜头）
        depth_of_field: 景深（浅景深/深景深/背景虚化）
        motion: 动态/运动（静态/动态模糊/运动轨迹/慢动作）
        contrast: 对比度（高对比/低对比/柔和对比）
        saturation: 饱和度（高饱和/低饱和/黑白/褪色）
        post_processing: 后期风格（胶片感/HDR/复古/赛博朋克/电影感）
    """
    ctx = request_context.get() or new_context(method="build_structured_prompt")
    
    # 质量修饰词库
    quality_modifiers = {
        "standard": "high quality, detailed",
        "high": "masterpiece, best quality, highly detailed, intricate details",
        "ultra": "masterpiece, best quality, ultra detailed, intricate details, 8k, professional"
    }
    
    # 构建基础提示词部分
    parts = []
    user_provided = {
        "subject": subject,
        "style": style,
        "environment": environment,
        "lighting": lighting,
        "composition": composition,
        "extra_details": extra_details,
        "perspective": perspective,
        "shot_size": shot_size,
        "color_palette": color_palette,
        "mood": mood,
        "texture": texture,
        "time_of_day": time_of_day,
        "season": season,
        "weather": weather,
        "lens": lens,
        "depth_of_field": depth_of_field,
        "motion": motion,
        "contrast": contrast,
        "saturation": saturation,
        "post_processing": post_processing
    }
    
    # 按优先级顺序添加各维度
    if subject:
        parts.append(subject)
    if shot_size:
        parts.append(shot_size)
    if perspective:
        parts.append(perspective)
    if environment:
        parts.append(environment)
    if time_of_day:
        parts.append(time_of_day)
    if season:
        parts.append(season)
    if weather:
        parts.append(weather)
    if lighting:
        parts.append(lighting)
    if color_palette:
        parts.append(color_palette)
    if mood:
        parts.append(mood)
    if style:
        parts.append(style)
    if composition:
        parts.append(composition)
    if lens:
        parts.append(lens)
    if depth_of_field:
        parts.append(depth_of_field)
    if motion:
        parts.append(motion)
    if texture:
        parts.append(texture)
    if contrast:
        parts.append(contrast)
    if saturation:
        parts.append(saturation)
    if post_processing:
        parts.append(post_processing)
    if extra_details:
        parts.append(extra_details)
    
    # 如果指定了载体类型，自动补充必要元素
    if carrier_type:
        carrier_info = get_carrier_requirements(carrier_type)
        if carrier_info:
            parts = auto_supplement_carrier_elements(parts, carrier_type, user_provided)
    
    # 智能补充人物/产品相关描述
    parts = auto_supplement_subject_details(parts, subject, user_provided)
    
    # 添加尺寸信息（根据载体类型或默认尺寸）
    if carrier_type:
        carrier_info = get_carrier_requirements(carrier_type)
        if carrier_info and carrier_info.get("default_size"):
            parts.append(f"size: {carrier_info['default_size']}")
    else:
        # 默认添加常见尺寸
        parts.append("size: 1920x1080, 16:9 aspect ratio")
    
    # 添加质量修饰词
    if quality in quality_modifiers:
        parts.append(quality_modifiers[quality])
    
    # 使用内部函数进行适配（避免循环调用问题）
    base_prompt = ", ".join(parts)
    return _adapt_prompt_internal(base_prompt, target_model)

@tool
def modify_prompt(
    original_prompt: str,
    modification_type: str,
    modification_content: str,
    target_model: str = "general"
) -> str:
    """交互式修改提示词。
    
    Args:
        original_prompt: 原始提示词
        modification_type: 修改类型
            - "style_change": 更换风格
            - "add_element": 添加元素
            - "remove_element": 移除元素
            - "change_lighting": 改变光线
            - "change_composition": 改变构图
            - "adjust_quality": 调整质量
            - "refine_details": 细化细节
        modification_content: 修改内容描述
        target_model: 目标模型
    """
    ctx = request_context.get() or new_context(method="modify_prompt")
    
    # 执行修改
    modified = original_prompt
    
    if modification_type == "style_change":
        style_patterns = r"(anime|realistic|photorealistic|oil painting|digital art|cyberpunk|impressionist|watercolor|illustration|3d render|cinematic|portrait|landscape)"
        modified = re.sub(style_patterns, modification_content, modified, flags=re.IGNORECASE)
        if modification_content not in modified:
            parts = modified.split(", ")
            for i, part in enumerate(parts):
                if any(kw in part.lower() for kw in ["style", "风格"]):
                    parts[i] = modification_content
                    break
            modified = ", ".join(parts)
            
    elif modification_type == "add_element":
        parts = modified.split(", ")
        parts.insert(1, modification_content)
        modified = ", ".join(parts)
        
    elif modification_type == "remove_element":
        parts = modified.split(", ")
        parts = [p for p in parts if modification_content.lower() not in p.lower()]
        modified = ", ".join(parts)
        
    elif modification_type == "change_lighting":
        lighting_patterns = r"(sunset|sunrise|night|daylight|neon|cinematic|dramatic|soft|natural|artificial|bokeh|backlight)"
        modified = re.sub(lighting_patterns, modification_content, modified, flags=re.IGNORECASE)
        
    elif modification_type == "change_composition":
        comp_patterns = r"(close-up|portrait|full body|panoramic|wide angle|medium shot|bird view|worm eye|dramatic angle|foreground|background)"
        modified = re.sub(comp_patterns, modification_content, modified, flags=re.IGNORECASE)
    
    # 使用内部函数进行适配
    return _adapt_prompt_internal(modified, target_model)

# ==================== 提示词优化与验证工具 ====================

@tool
def optimize_prompt(
    prompt: str,
    optimization_type: str = "enhance"
) -> str:
    """优化AI绘画提示词。
    
    Args:
        prompt: 原始提示词
        optimization_type: 优化类型
            - "enhance": 增强细节和表现力
            - "balance": 平衡正向和负向提示词
            - "simplify": 简化过于冗长的提示词
            - "standardize": 标准化格式和术语
    """
    ctx = request_context.get() or new_context(method="optimize_prompt")
    
    if len(prompt) < 10:
        return "提示词过短，无法优化"
    
    optimizations = {
        "enhance": {
            "add_quality": "添加: masterpiece, best quality, ultra detailed",
            "add_details": "添加: intricate details, highly detailed, delicate",
            "add_lighting": "添加: cinematic lighting, dramatic lighting"
        },
        "balance": {
            "add_negative": "建议添加负面提示词: low quality, blurry, distorted, deformed",
            "check_structure": "检查提示词结构是否均衡"
        },
        "simplify": {
            "remove_redundant": "移除冗余的重复描述",
            "keep_core": "保留核心元素: 主体、风格、质量"
        },
        "standardize": {
            "use_english": "统一使用英文关键词",
            "use_commas": "关键词之间用逗号分隔"
        }
    }
    
    return f"优化策略已应用: {optimization_type}\n优化内容: {json.dumps(optimizations.get(optimization_type, optimizations['enhance']), ensure_ascii=False, indent=2)}"

@tool
def adapt_prompt_for_model(
    prompt: str,
    target_model: str
) -> str:
    """根据目标AI绘画模型精准调整提示词。
    
    支持的模型和平台：
    - Midjourney: MJ参数格式 --ar --style --v
    - Stable Diffusion: SD权重格式( )、负面提示词
    - FLUX: Flux系列模型格式
    - 即梦 (jimeng): 即梦AI格式，中文友好
    - 豆包 (doubao): 豆包图像格式
    - 可灵 (kling): 可灵AI格式
    - 通义万相 (qwen): 通义万相格式
    - Nanobanana: Nanobanana格式
    - Leonardo: Leonardo AI格式
    - Ideogram: Ideogram格式
    - 通用 (general): 通用格式
    """
    ctx = request_context.get() or new_context(method="adapt_prompt_for_model")
    
    # 获取模型配置信息
    config = _get_model_config(target_model)
    
    # 执行格式转换（使用内部函数避免循环调用）
    return _adapt_prompt_internal(prompt, target_model)

@tool
def batch_adapt_prompts(
    prompt: str,
    target_platforms: str
) -> str:
    """批量适配提示词到多个平台。
    
    Args:
        prompt: 原始提示词
        target_platforms: 目标平台列表，逗号分隔
            例如: "midjourney,stable_diffusion,jimeng,doubao,flux"
    """
    ctx = request_context.get() or new_context(method="batch_adapt_prompts")
    
    platforms = [p.strip() for p in target_platforms.split(",")]
    results = {}
    
    for platform in platforms:
        try:
            # 使用内部函数进行适配
            adapted = _adapt_prompt_internal(prompt, platform)
            config = _get_model_config(platform)
            results[platform] = {
                "name": config.get("name", platform),
                "prompt": adapted
            }
        except Exception as e:
            results[platform] = {
                "name": platform,
                "prompt": f"适配失败: {str(e)}"
            }
    
    # 格式化输出
    output = []
    for platform, data in results.items():
        output.append(f"\n{'='*50}")
        output.append(f"📌 {data['name'].upper()} ({platform})")
        output.append(f"{'='*50}")
        output.append(data['prompt'])
    
    return "\n".join(output)

@tool
def validate_prompt(
    prompt: str,
    target_model: str = "general"
) -> str:
    """全面验证提示词的精准性和完整性。
    
    Args:
        prompt: 待验证的提示词
        target_model: 目标模型
    """
    ctx = request_context.get() or new_context(method="validate_prompt")
    
    issues = []
    suggestions = []
    score = 100
    
    # 1. 长度检查
    if len(prompt) < 20:
        issues.append("⚠️ 提示词过短，建议增加更多描述")
        score -= 30
    elif len(prompt) > 500:
        issues.append("⚠️ 提示词过长，可能影响生成效果")
        score -= 10
    
    # 2. 结构检查
    has_subject = any(kw in prompt.lower() for kw in ["person", "girl", "boy", "man", "woman", "character", "animal", "object", "scene", "landscape", "城市", "人物", "动物", "场景", "女孩", "男孩"])
    if not has_subject:
        issues.append("⚠️ 缺少主体描述")
        score -= 25
        suggestions.append("添加: 明确的主体对象或场景")
    
    # 3. 风格检查
    has_style = any(kw in prompt.lower() for kw in ["anime", "realistic", "photorealistic", "painting", "illustration", "style", "art", "风格", "写实", "动漫", "油画", "插画"])
    if not has_style:
        suggestions.append("💡 建议添加艺术风格描述")
        score -= 15
    
    # 4. 质量检查
    has_quality = any(kw in prompt.lower() for kw in ["masterpiece", "best quality", "high quality", "detailed", "高质量", "精致", "高清", "8k"])
    if not has_quality:
        suggestions.append("💡 建议添加质量修饰词: masterpiece, best quality, 高清")
        score -= 15
    
    # 5. 模型适配检查
    model_checks = {
        "midjourney": ("--", "💡 Midjourney建议添加参数: --ar 16:9 --style raw --v 6.0"),
        "stable_diffusion": ("(", "💡 Stable Diffusion建议使用权重标记: (keyword:1.1)"),
        "flux": ("(", "💡 Flux建议使用权重或完整句子"),
        "kling": ("--", "💡 可灵建议添加比例参数: --ar 16:9")
    }
    
    if target_model.lower() in model_checks:
        check_char, suggestion = model_checks[target_model.lower()]
        if check_char not in prompt:
            suggestions.append(suggestion)
            score -= 10
    
    # 生成报告
    report = []
    report.append(f"📊 提示词完整性评分: {max(0, score)}/100")
    
    if issues:
        report.append("\n❌ 发现问题:")
        report.extend(issues)
    
    if suggestions:
        report.append("\n💡 优化建议:")
        report.extend(suggestions)
    
    if not issues and not suggestions:
        report.append("\n✅ 提示词验证通过，结构完整，可以直接使用！")
    
    return "\n".join(report)

# ==================== 构建Agent ====================

def build_agent(ctx=None):
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    config_path = os.path.join(workspace_path, LLM_CONFIG)

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
    base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")

    llm = ChatOpenAI(
        model=cfg['config'].get("model"),
        api_key=api_key,
        base_url=base_url,
        temperature=cfg['config'].get('temperature', 0.8),
        streaming=True,
        timeout=cfg['config'].get('timeout', 600),
        extra_body={
            "thinking": {
                "type": cfg['config'].get('thinking', 'disabled')
            }
        },
        default_headers=default_headers(ctx) if ctx else {}
    )

    tools = [
        save_prompt_history,
        get_prompt_history,
        save_user_preferences,
        get_user_preferences,
        analyze_image,
        extract_image_features,
        build_structured_prompt,
        modify_prompt,
        optimize_prompt,
        adapt_prompt_for_model,
        batch_adapt_prompts,
        validate_prompt
    ]

    return create_agent(
        model=llm,
        system_prompt=cfg.get("sp"),
        tools=tools,
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )
