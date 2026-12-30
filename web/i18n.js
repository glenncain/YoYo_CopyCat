import lessons from './lessons.json' with {type:'json'}

// Chinese is the source language. Translate UI text before inserting user data.
const english = {
  '退出 YoYo CopyCat AI':'Quit YoYo CopyCat AI', '退出':'Quit', '正在退出':'Quitting',
  '退出会停止本地服务，正在解析的任务会先完成。只关闭网页可让服务继续运行。':'Quitting stops the local service after pending analysis finishes. Close just this tab to keep it running.',
  '可以关闭此标签页。下次使用时请重新启动 YoYo CopyCat AI。':'You can close this tab. Launch YoYo CopyCat AI again to reopen the workbench.',
  'YoYo CopyCat AI · 悠悠球招式研习室':'YoYo CopyCat AI · Yo-yo studio',
  '练习台':'Practice', '我的招式':'My tricks', '使用指南':'Guide', '上传视频':'Upload video',
  '下载并安装更新':'Download and install update', '下载中…':'Downloading…',
  '安装程序已启动，请在安装完成后重新打开应用。':'Installer started. Reopen the app after installation.',
  '更新失败，请在解析结束后重试。':'Update failed. Finish any active analysis and try again.',
  '每根绳的收放或搭绳状态与当前三维绳路长度':'String state and 3D path length',
  '按绳序列出当前帧标记的接触，遮挡处为推断':'Finger contacts in string order. Hidden contacts are inferred.',
  '自由':'Free', '正面':'Front', '侧面':'Side', '背面':'Back', '俯视':'Top', '镜像':'Mirror',
  '模型镜像':'Mirror model', '左右翻转三维模型，原片与步骤保持原方向':'Flip the model only. Video and steps stay in source orientation.',
  '全景预览':'Panorama preview', '动作 JSON':'Motion JSON',
  '拖动旋转 · 滚轮缩放':'Drag to rotate · Scroll to zoom', '聚焦双手':'Focus on hands',
  '放大':'Zoom in', '缩小':'Zoom out', '重置视角':'Reset view', '时间轴':'Timeline',
  '上一帧 (←)':'Previous frame (←)', '播放或暂停 (空格)':'Play or pause (Space)', '下一帧 (→)':'Next frame (→)',
  '原片对照':'Compare with source', '原片':'Video', '播放速度':'Speed', '循环播放':'Loop', '全屏':'Full screen',
  '动作拆解':'Steps', '按原片方向':'Source orientation', '循环当前步骤':'Loop step', '取消步骤循环':'Stop looping step',
  '显示设置':'Display', '关闭后仍显示双手':'Hands remain visible', '人物模型':'Body', '悠悠球绳':'String',
  '运动轨迹':'Trail', '空间网格':'Grid', '关闭':'Close', '单目估算':'Single-camera estimate', '标定还原':'Calibrated replay',
  '单手线上':'Single string', '双手回旋':'Two-handed looping', '双手线上':'Two-handed string',
  '离绳':'Offstring', '离手':'Freehand', '搭绳':'Mounted', '常态':'Normal', '发球':'Throw', '回收':'Return',
  '橙绳':'Orange', '青绳':'Teal', '本地服务暂时不可用':'Local service unavailable',
  '无法完成操作':'Something went wrong', '重新选择文件':'Choose another file', '上传招式视频':'Upload a trick',
  '点击选择或拖入视频':'Choose or drop a video', '建议正面拍摄，双手和球保持在画面内':'Use a front view with both hands and the yo-yo in frame.',
  '组别':'Division', '绳长模式':'String length mode', '自动':'Auto', '按画面':'Match video', '严格守恒':'Fixed length',
  '整绳长度（米）':'Total length (m)', '标定或自动估计':'Calibrated or estimated', '左手绳长（米）':'Left string (m)',
  '留空与右手相同':'Same as right if blank', '右手绳长（米）':'Right string (m)',
  '按原片方向解析，练习时可开启模型镜像。遮挡、深度和绕绳关系为估算。':'Analysis follows the video. You can mirror the model later. Hidden positions, depth and wraps are estimates.',
  '限 120 秒、256 MB 以内。原片和结果保存在本机，AI 精修限 30 秒。':'Up to 120 seconds and 256 MB, or 30 seconds for AI refinement. Videos and replays are stored on this device.',
  '开始解析':'Analyze video', '导入动作 JSON':'Import motion JSON', '下载协议':'Download schema',
  '自动匹配原片和组别的本地标定，未指定模式时按画面还原绳路。':'Use a matching local calibration or follow the visible string path.',
  '按可见绳路还原，未确认的余量不会强行弯成松圈。':'Follow the visible path and leave unexplained slack unassigned.',
  '每帧用足放出的绳长。绳长估计偏大时，直线可能弯曲。':'Use all released string in each frame. Overestimation can bend straight segments.',
  '绳长从系绳中指量到自由端，球离绳时绳长不变。':'Measure from the tied finger to the free end, including during flight. ',
  '请选择 256 MB 以内的视频':'Choose a video up to 256 MB', '绳长须大于 0 米':'Enter a positive length',
  '正在解析':'Analyzing', '准备视频和模型…':'Preparing video and model…',
  '可关闭窗口继续练习，完成后在「我的招式」中查看。':'Keep practicing while this runs. Find your replay in My tricks.',
  '解析完成，已保存到「我的招式」':'Replay saved to My tricks', '等待解析':'Queued',
  '追踪人体、手指和球位':'Tracking body, fingers and yo-yos', '重建绳路并生成回放':'Reconstructing strings and replay',
  '按组别查看':'Filter by division', '招式列表':'Tricks', '导出当前动作 JSON':'Export current JSON', '上传或导入':'Upload or import',
  '重新加载':'Reload', '重命名':'Rename', '删除':'Delete', '确认删除':'Confirm deletion', '取消':'Cancel',
  '删除后无法恢复。若没有其他招式使用此视频，工作台保存的原片和预览也会删除。':'This cannot be undone. The saved video and preview will also be deleted if no other replay uses them.',
  '删除后无法恢复。':'This cannot be undone.', '已删除。':'Deleted. ', '招式名称':'Trick name', '保存':'Save',
  '请输入 1 至 120 个字符的招式名称':'Enter a name of 1 to 120 characters', '暂无招式，可上传视频或导入 JSON。':'No tricks yet. Upload a video or import JSON.',
  '全部组别':'All divisions', '全部':'All', '未找到指定记录':'Replay unavailable', '加载失败':'Could not load',
  'AI 设置':'AI settings', 'AI 已就绪':'AI ready', '尚未填写 API Key':'No API key yet', '开始练习':'Start practicing',
  '填写自己的 Claude API Key 后，工作台可直接用 Claude 对照原片还原绳路，无需安装其他 Agent。':'Add your own Claude API key and the workbench can use Claude to reconstruct the string from your video. No separate agent is needed.',
  '模型':'Model', '每段视频费用上限（美元）':'Spending limit per video (USD)',
  '精修时，视频画面会发送给 Anthropic 并按用量计入你的 API 账户。Key 以明文保存在本机安装目录的 .yoyo 文件夹中。':'Refining sends video frames to Anthropic and bills your API account for usage. The key is stored unencrypted in the .yoyo folder of this installation.',
  '获取 API Key':'Get an API key', '移除已保存的 Key':'Remove saved key', '使用环境变量 ANTHROPIC_API_KEY':'Using ANTHROPIC_API_KEY from the environment',
  '已保存':'Saved', '正在检查…':'Checking…', 'AI 设置已保存':'AI settings saved',
  'AI 精修':'Refine with AI', '用 Claude 对照原片重新还原绳路':'Reconstruct the string again with Claude, using the video',
  'AI 精修中':'Refining with AI', 'AI 精修完成':'Refinement complete', 'AI 精修提前结束':'Refinement stopped early', 'AI 精修未完成':'Refinement did not finish',
  'AI 精修完成，已保存到「我的招式」':'AI refinement saved to My tricks', '原有回放没有改动。':'Your existing replay is unchanged.',
  '可能需要较长时间。可关闭窗口继续练习，完成后会另存为新回放，原有回放保留。':'This can take a while. You can close this window and keep practicing. The result is saved as a new replay and the existing one is kept.',
  '取消精修':'Cancel refinement', '已保存最后一次求解结果，请对照原片核实。':'The last solved result was saved. Check it against the video.',
  '估计费用':'Estimated cost', '查看回放':'View replay', '开始精修':'Start refining',
  'Claude 会逐帧查看原片、标出可见的绳，再反复求解并核对三维回放。结果另存为新回放。':'Claude looks through the video, marks the visible string, then solves and checks the 3D replay. The result is saved as a new replay.',
  '视频画面会发送给 Anthropic，并按用量计入你的 API 账户，达到设定的费用上限后停止。':'Video frames are sent to Anthropic and usage is billed to your API account. Work stops once your spending limit is reached.',
  '解析后用 AI 精修。画面会发送给 Anthropic，并按用量计费。':'Refine with AI after analysis. Frames are sent to Anthropic and usage is billed.',
  '要在解析后用 AI 精修，请先在使用指南的 AI 设置中填写 API Key。':'To refine with AI after analysis, first add an API key under Guide, AI settings.',
  'Claude 正在分析':'Claude is analyzing', '正在分析':'Analyzing', '查看原片':'Looking at the video', '核对候选轨迹':'Checking tracked positions', '查阅分析规则':'Reading the analysis rules',
  '记录可见绳线':'Marking the visible string', '编写绳路假设':'Working out the string route', '修订绳路假设':'Correcting the string route',
  '求解并复核回放':'Solving and checking the replay', '检查求解结果':'Inspecting the solved replay', '整理结果':'Finishing up',
  '请先在 AI 设置中填写 Claude API Key':'Add a Claude API key in AI settings first', 'Claude API Key 无效，请在 AI 设置中更新':'This Claude API key is not valid. Update it in AI settings.',
  '此 API Key 没有使用该模型的权限':'This API key does not have permission to use the model', '此 API Key 无法使用所选模型':'The selected model is not available to this API key',
  'Claude API 请求过于频繁，请稍后重试':'Too many Claude API requests. Try again later.', '无法连接 Claude API，请检查网络':'Could not reach the Claude API. Check your connection.',
  'Claude API 请求失败':'The Claude API request failed', 'Claude 返回了无法读取的内容，请重试':'Claude returned something unreadable. Try again.',
  '已取消 AI 精修':'AI refinement cancelled', 'Claude 提前停止了分析':'Claude stopped the analysis early', 'Claude 提前停止了分析，尚未得到可用回放':'Claude stopped early, before producing a usable replay',
  '已达到费用上限':'Spending limit reached', '已达到费用上限，尚未得到可用回放':'Spending limit reached before a usable replay was ready',
  '已达到分析步数上限':'Step limit reached', '已达到分析步数上限，尚未得到可用回放':'Step limit reached before a usable replay was ready',
  'AI 精修支持 30 秒以内的视频，请先截取要分析的招式':'AI refinement supports videos up to 30 seconds. Trim the video to the trick first.',
  'AI 精修失败，请查看本地日志':'AI refinement failed. See the local log.', '已有 AI 精修在进行，请等待完成或先取消':'A refinement is already running. Wait for it or cancel it first.',
  '未找到视频':'Video not found', '未找到任务':'Task not found',
  '下载 JSON Schema':'JSON Schema', '本地 API 文档':'Local API',
  '联系作者':'Send feedback', '可将动作 JSON 和对应视频打包后发至':'Zip the motion JSON and matching video and send them to',
  '请先确认文件中没有需要保密的信息。':'Check for private information first.',
  '文件被占用或无法移动，请稍后重试':'File in use. Try again later.', '记录不存在':'Replay not found',
  '解析失败，请检查视频格式和本地模型':'Analysis failed. Check the video format and local model.',
  '请选择 2 帧以上、120 秒以内的有效视频':'Choose a valid video with at least two frames and up to 120 seconds.',
  '向上提球':'Lift the yo-yo', '向下落球':'Lower the yo-yo', '向右移球':'Move right', '向左移球':'Move left',
  '近手控球':'Control near the hand', '稳定球位':'Hold steady', '疑似搭绳':'Possible mount',
  '放慢播放，观察托绳手食指和球槽的相对位置。':'Slow down and compare the index finger with the gap.',
  '这段球位识别较弱，请对照原片核实。':'Low tracking confidence. Check against the video.'
}

export let en=false
export function t(text){
  if(!en)return text
  if(Object.hasOwn(english,text))return english[text]
  if(Object.hasOwn(lessons,text))return lessons[text]
  return text.replace(/^正面看，球心横移约 (\d+) 厘米，升降约 (\d+) 厘米。$/,
    'Front view displacement is about $1 cm horizontally and $2 cm vertically.')
}
export function translate(root){
  if(!en)return
  for(const el of [root,...root.querySelectorAll('*')]){
    for(const attr of ['title','aria-label','placeholder']){
      if(el.hasAttribute(attr))el.setAttribute(attr,t(el.getAttribute(attr)))
    }
    for(const node of el.childNodes){
      if(node.nodeType===3 && node.textContent.trim())node.textContent=t(node.textContent.trim())
    }
  }
}
export function setLanguage(lang){
  en=lang==='en'
  document.documentElement.lang=en?'en':'zh-CN'
  translate(document.documentElement)
}
