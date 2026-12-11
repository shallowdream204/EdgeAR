import logging
import os
import random
import re
import warnings
import gradio as gr
import math


from edgear import EdgeART2IPipeline

# ==================== Environment Variables ==================================
MODEL_PATH = os.environ.get(
    "EDGEAR_MODEL_PATH",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models", "EdgeAR-14B-64x"
    ),
)

# =============================================================================
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# ==================== Resolution Settings ====================================
RAW_RESOLUTIONS = [
    [1024, 1024],
    [1152, 896],
    [896, 1152],
    [1280, 768],
    [768, 1280],
    [1536, 640],
    [640, 1536],
    [1920, 512],
    [512, 1920],
    [2048, 512],
    [512, 2048],
]

RESOLUTION_CHOICES = []
for w, h in RAW_RESOLUTIONS:
    divisor = math.gcd(w, h)
    ratio_w = w // divisor
    ratio_h = h // divisor
    label = f"{w}x{h} ({ratio_w}:{ratio_h})"
    RESOLUTION_CHOICES.append(label)

DEFAULT_RES = "1024x1024 (1:1)"

EXAMPLE_PROMPTS = [
    [
        "一幅具有电影感的胶片肖像，一位美丽的中国女生，凌乱的黑发在风中飘动遮住脸庞，眼神灵动地看着镜头。她在画面的左1/3处。她围着一条厚实的鲜红色针织围巾，穿着一件破旧的米色羊羔毛外套。背景是日落时分寒冷、干枯的荒野和远山。强烈的金色逆光直射镜头，产生巨大的镜头眩光和朦胧的光晕效果，空气中有尘埃感。胶片颗粒质感，浅景深，自然原始的风格。"
    ],
    [
        "这是一张以“阿勒泰印象”为主题的宣传海报，采用刺绣风格的插画形式，视觉上充满质感与艺术感。画面中，粉色与黑色相间的山峦巍峨矗立，山顶覆雪，山间点缀着翠绿的松树；山脚下是茂密的森林，绿色草地上散布着白色的羊群、棕色的马匹，还有一座木屋和具有新疆特色的白色毡房，几位人物在毡房附近活动，呈现出阿勒泰的游牧生活场景。文字内容方面，“XinJiang 新疆 阿勒泰印象”的标题醒目，其中“XinJiang”和“新疆”采用富有刺绣纹理的粉色艺术字体，展现了新疆阿勒泰自然风光与游牧风情，整体画面色彩柔和，充满诗意与人文气息。草地近景有一只白色绵羊与一头棕色牛悠然伫立，旁边还有一座木质小屋，整体色彩以粉、绿、黑、白为主"
    ],
    [
        "一位穿着粉色吊带罗纹长裙的亚洲少女，外搭一件米白色毛绒短开襟衫，在阳光洒落的森林小径上侧身回眸。她拥有淡粉色薰衣草发色的甜美脸庞，发间别着一朵白色小花。黄金时段的光线穿过浓密的树叶，在深绿色的背景上形成美丽的景深光斑 和柔和光晕。电影级肖像摄影，超高画质，细腻的皮肤纹理，强调少女的温柔与唯美浪漫的日系氛围。"
    ],
    [
        "A surreal double exposure portrait that blends a woman’s face with a beautiful seascape. The overall mood is dreamy and mystical, with rich colors and intricate details."
    ],
    [
        "A close-up, macro photography stock photo of a strawberry intricately sculpted into the shape of a hummingbird in mid-flight, its wings a blur as it sips nectar from a vibrant, tubular flower. The backdrop features a lush, colorful garden with a soft, bokeh effect, creating a dreamlike atmosphere. The image is exceptionally detailed and captured with a shallow depth of field, ensuring a razor-sharp focus on the strawberry-hummingbird and gentle fading of the background. The high resolution, professional photographers style, and soft lighting illuminate the scene in a very detailed manner, professional color grading amplifies the vibrant colors and creates an image with exceptional clarity. The depth of field makes the hummingbird and flower stand out starkly against the bokeh background."
    ],
    [
        "游戏海报，治愈系农场风，彩色小镇与田野插画，阳光明亮，大标题：『丰收日』，小字：『现已上线』，圆润粗字体，版式简洁。"
    ],
    [
        "室内中景人像摄影，复古胶片风格，电影叙事感画面。一位清纯气质的年轻女性，留着黑色齐刘海长直发，妆容清透伪素颜，皮肤白皙透亮。她身穿一件质地柔软、淡绿色的马海毛（Mohair）绒毛毛衣，质感毛绒蓬松，下身搭配淡青色棉麻长裙。人物慵懒地蜷缩/侧卧在沙发角落，身体姿态放松柔软，呈现自然的C型曲线。一只手轻轻拿着一颗鲜红的番茄靠近脸颊和下巴，眼神迷离、温柔且深情地直视镜头，表情处于放空与凝视之间，极具故事感。复古文艺的室内一角，沙发上铺着淡雅的复古碎花布艺沙发罩，身旁放着一盘红色的番茄作为前景点缀。背景虚化，隐约可见室内的陈设与绿植，整体环境色调偏向青绿色的胶片感。极具艺术感的局部自然光（丁达尔效应光斑）。一束明亮的午后阳光精准地照射在手部、手中的番茄以及面部一侧，形成强烈的明暗对比（Chiaroscuro）。高光部分带有光晕（Bloom），阴影部分呈现胶片特有的青蓝色调，光影层次丰富。。慵懒、静谧、梦幻、日系文艺、情绪感强、高级且富有夏末秋初的诗意。。模拟胶片相机（如Contax T3或Pentax 67）拍摄，使用50mm标准定焦镜头，大光圈（f/1.8）制造柔和的背景虚化。后期加入明显的粗颗粒胶片滤镜（Heavy Film Grain）和色彩偏移，增强模拟摄影的真实感与年代感。极度真实的皮肤质感，保留面部微小的毛孔和纹理，拒绝过度磨皮；马海毛毛衣在逆光下呈现出清晰的绒毛光晕边缘；番茄表面光滑的高光反射；碎花布料的褶皱细节；整体画面覆盖一层复古的胶片噪点。"
    ],
]


def get_resolution(resolution_str):
    match = re.search(r"(\d+)\s*[×x]\s*(\d+)", resolution_str)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 1024, 1024


def load_models(model_path):
    print(f"Loading EdgeAR model from {model_path}...")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model directory not found: {model_path}. See README.md."
        )

    pipe = EdgeART2IPipeline(
        model_path=model_path,
        device="cuda",
        sampler=os.environ.get("EDGEAR_SAMPLER", "euler_maruyama"),
    )
    return pipe


def generate_image(
    pipe,
    prompt,
    resolution,
    seed=42,
    guidance_scale=7.5,
    num_inference_steps=50,
):
    width, height = get_resolution(resolution)

    images = pipe.generate(
        prompt=prompt,
        height=height,
        width=width,
        num_sampling_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        num_images=1,
        seed=seed,
    )

    return images[0]


pipe = None


def init_app():
    global pipe
    pipe = load_models(MODEL_PATH)
    print("Model loaded successfully.")


def generate(
    prompt,
    resolution,
    seed=42,
    steps=50,
    guidance_scale=7.5,
    random_seed=True,
    gallery_images=None,
    progress=gr.Progress(track_tqdm=True),
):
    if random_seed:
        new_seed = random.randint(1, 1000000)
    else:
        new_seed = seed if seed != -1 else random.randint(1, 1000000)

    if pipe is None:
        raise gr.Error("Model not loaded.")

    print(
        f"Generating: Prompt='{prompt[:20]}...', Res={resolution}, Seed={new_seed}, Steps={steps}, CFG={guidance_scale}"
    )

    try:
        image = generate_image(
            pipe=pipe,
            prompt=prompt,
            resolution=resolution,
            seed=new_seed,
            guidance_scale=guidance_scale,
            num_inference_steps=int(steps),
        )
    except Exception as e:
        raise gr.Error(f"Generation failed: {str(e)}")

    if gallery_images is None:
        gallery_images = []

    gallery_images = [image] + gallery_images

    return gallery_images, str(new_seed), int(new_seed)


# ==================== Course Report UI =======================================

REPORT_HEADER = """
<header class="report-header">
    <h1>EdgeAR:</h1>
    <h2>Deploying a 14B Autoregressive<br>Text-to-Image Model on Edge GPUs</h2>
    <div class="report-authors">
        <div><span>Yuang Ai</span><small>(1155281977)</small></div>
        <div><span>Kaituo Feng</span><small>(1155251142)</small></div>
        <div><span>Jiangshan Wang</span><small>(1155281975)</small></div>
    </div>
    <p class="report-affiliation">The Chinese University of Hong Kong</p>
</header>
"""

theme = gr.themes.Default(
    primary_hue="orange",
    secondary_hue="orange",
    neutral_hue="gray",
    font=["Arial", "Helvetica", "sans-serif"],
).set(
    body_background_fill="white",
    body_background_fill_dark="white",
    body_text_color="#202020",
    body_text_color_dark="#202020",
    background_fill_primary="white",
    background_fill_primary_dark="white",
    background_fill_secondary="#fafafa",
    background_fill_secondary_dark="#fafafa",
    block_background_fill="white",
    block_background_fill_dark="white",
    block_border_color="#e5e5e5",
    block_border_color_dark="#e5e5e5",
    block_label_text_color="#626262",
    block_label_text_color_dark="#626262",
    block_label_background_fill="white",
    block_label_background_fill_dark="white",
    input_background_fill="white",
    input_background_fill_dark="white",
    input_border_color="#dedede",
    input_border_color_dark="#dedede",
    button_primary_background_fill="#ff8208",
    button_primary_background_fill_dark="#ff8208",
    button_primary_background_fill_hover="#ed7300",
    button_primary_background_fill_hover_dark="#ed7300",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
    button_primary_border_color="#f47b00",
    button_primary_border_color_dark="#f47b00",
)

css = """
.gradio-container {
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 0 clamp(14px, 2vw, 28px) 36px !important;
    color-scheme: light;
}
.gradio-container .main { padding: 0 !important; max-width: none !important; }
.report-header {
    text-align: center;
    padding: 12px 0 28px;
    margin-bottom: 14px;
    border-bottom: 1px solid #e5e5e5;
    color: #202020;
}
.report-header h1 {
    margin: 0 0 12px;
    color: #605bd5;
    font-size: 48px;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -1.5px;
}
.report-header h2 {
    margin: 0;
    font-size: 28px;
    font-weight: 700;
    line-height: 1.4;
    letter-spacing: -0.7px;
}
.report-authors {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 32px;
    margin: 24px 0 18px;
}
.report-authors span { display: block; font-size: 18px; font-weight: 600; }
.report-authors small { display: block; margin-top: 6px; color: #999; font-size: 13px; }
.report-affiliation { margin: 0; color: #999; font-size: 14px; }
#report-workspace { gap: 20px; align-items: flex-start; }
#report-controls { gap: 18px; }
#prompt-settings, #seed-settings, #sampling-settings {
    padding: 14px;
    border: 1px solid #e5e5e5;
    border-radius: 5px;
    background: white;
    box-shadow: 0 1px 3px rgb(0 0 0 / 3%);
}
#prompt-settings > .form { gap: 18px; }
#prompt-settings > #prompt-settings { padding: 0; border: 0; box-shadow: none; }
#prompt-settings .form, #seed-settings .form, #sampling-settings .form { border: 0; }
#prompt-input textarea { min-height: 108px; font-size: 16px; }
#seed-settings { align-items: center; }
#generate-button { min-height: 50px; font-size: 18px; font-weight: 600; border-radius: 5px; }
#examples-title { margin-top: 0; }
#examples-title h3 { font-size: 20px; }
#generated-images { border-radius: 6px; background: white; }
#generated-images .image-frame img { object-fit: contain; }
@media (max-width: 760px) {
    .report-header { padding-top: 20px; }
    .report-header h1 { font-size: 38px; }
    .report-header h2 { font-size: 21px; }
    .report-authors { gap: 18px; }
    .report-authors span { font-size: 15px; }
    #report-workspace { flex-direction: column; }
    #report-workspace > div { width: 100%; min-width: 0 !important; }
    #generated-images { height: 440px !important; }
}
"""

with gr.Blocks(title="EdgeAR | Course Report", analytics_enabled=False) as demo:
    gr.HTML(REPORT_HEADER)

    with gr.Row(elem_id="report-workspace"):
        with gr.Column(scale=1, min_width=320, elem_id="report-controls"):
            with gr.Group(elem_id="prompt-settings"):
                prompt_input = gr.Textbox(
                    label="Prompt",
                    lines=3,
                    placeholder="Describe the image you want to generate…",
                    elem_id="prompt-input",
                )
                resolution = gr.Dropdown(
                    value=DEFAULT_RES,
                    choices=RESOLUTION_CHOICES,
                    label="Resolution (Width x Height)",
                )

            with gr.Row(elem_id="seed-settings"):
                seed = gr.Number(label="Seed", value=42, precision=0, min_width=120)
                random_seed = gr.Checkbox(
                    label="Random Seed", value=True, min_width=120
                )

            with gr.Row(elem_id="sampling-settings"):
                steps = gr.Slider(
                    label="Diffusion Sampling Steps",
                    minimum=10,
                    maximum=100,
                    value=20,
                    step=1,
                )
                guidance_scale = gr.Slider(
                    label="CFG Guidance Scale",
                    minimum=1.0,
                    maximum=15.0,
                    value=7.5,
                    step=0.5,
                )

            generate_btn = gr.Button(
                "Generate", variant="primary", elem_id="generate-button"
            )
            gr.Markdown("### 📝 Example Prompts", elem_id="examples-title")
            gr.Examples(
                examples=EXAMPLE_PROMPTS,
                inputs=prompt_input,
                label="Examples",
                examples_per_page=len(EXAMPLE_PROMPTS),
                elem_id="report-examples",
                example_labels=[
                    row[0][:100] + ("…" if len(row[0]) > 100 else "")
                    for row in EXAMPLE_PROMPTS
                ],
            )

        with gr.Column(scale=1, min_width=320):
            output_gallery = gr.Gallery(
                label="Generated Images",
                columns=1,
                rows=1,
                height=740,
                object_fit="contain",
                preview=True,
                format="png",
                interactive=False,
                elem_id="generated-images",
            )
            used_seed = gr.Textbox(label="Seed Used", interactive=False, visible=False)

    generate_btn.click(
        generate,
        inputs=[
            prompt_input,
            resolution,
            seed,
            steps,
            guidance_scale,
            random_seed,
            output_gallery,
        ],
        outputs=[output_gallery, used_seed, seed],
        api_visibility="public",
    )

if __name__ == "__main__":
    init_app()
    demo.launch(
        css=css,
        theme=theme,
        footer_links=[],
        share=os.environ.get("GRADIO_SHARE", "0") == "1",
    )
