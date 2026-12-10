# OSFaceLab

## 项目简介

OSFaceLab 是操作系统课程综合实验的 Android 应用，在设备端使用 CameraX 获取前置相机画面，依次完成 SCRFD 人脸检测与五点定位、MiniFASNetV2 活体检测和 EdgeFace-XXS 身份匹配。双进程模式下，UI 进程负责相机、帧限流和界面更新，通过 AIDL 将 JPEG 帧交给独立的 `:face_ai` 服务进程推理。界面的「系统运行状态」可查看进程 PID、IPC 次数、信号量许可、限流丢弃及关键时序。横屏时状态和控制区位于预览左侧。

## 构建环境

| 项目 | 配置 |
| --- | --- |
| IDE | Android Studio。具体版本见本机 **Help → About** |
| 设备 | OPPO PLW110，Android 16（API 36） |
| Android SDK | compileSdk 37、targetSdk 37、minSdk 24，以 [app/build.gradle.kts](app/build.gradle.kts) 为准 |
| Android Gradle Plugin | 9.5.2，见 [版本目录](gradle/libs.versions.toml) |
| Gradle / JDK | Wrapper 9.6.0，Gradle Daemon 配置 JDK 25，应用 Java 源码与字节码兼容级别为 11。在 Windows 运行 `.\gradlew.bat --version` 检查实际 Gradle 与 JVM |
| ONNX Runtime | `com.microsoft.onnxruntime:onnxruntime-android:1.23.2` |

## 模型与许可

模型文件位于 `app/src/main/assets/`。下表列出上游和当前产物的可核实信息。复现导出时应记录权重下载地址、版本、导出脚本与 ONNX opset。

| 模型文件 | 来源与转换 | 许可及再分发 |
| --- | --- | --- |
| `det_500m.onnx` | [InsightFace SCRFD-500M-KPS](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)。工程直接加载 ONNX，文件标记为 PyTorch 导出 | [InsightFace 模型条款](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) 将预训练模型用途限定为非商业研究。公开分发前需确认该权重的具体授权 |
| `minifasnetv2.onnx` | [MiniVision Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) 的 MiniFASNetV2。产物标记为 PyTorch 导出的 ONNX，原始 checkpoint、脚本和参数待补录 | [上游仓库采用 Apache-2.0](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE)。需确认该许可证覆盖具体权重和转换件，分发时按适用条款保留声明 |
| `edgeface_xxs.onnx` | [Idiap EdgeFace-XXS](https://github.com/otroshi/edgeface)。产物标记为 PyTorch 导出的 ONNX，原始 checkpoint、脚本和参数待补录 | [上游仓库采用 BSD 3-Clause](https://github.com/otroshi/edgeface/blob/main/LICENSE)。需确认该许可证覆盖具体权重和转换件，分发时按适用条款附带版权、许可和免责声明 |

`test_face.jpg`、`edgeface_test/` 和 `minifas_test/` 属于静态测试素材，源图、衍生裁剪及模型输入的来源和公开分享权限仍待核对。公开发布含这些资产的源码或 APK 前，应补齐授权或换用允许分享的素材。

## 构建与运行

1. 用 Android Studio 打开工程根目录，在 SDK Manager 安装工程要求的 SDK，将 `local.properties` 的 `sdk.dir` 指向本机 Android SDK。
2. 当前 [Gradle Wrapper](gradle/wrapper/gradle-wrapper.properties) 使用 `file:///D:/Android/gradle-9.6.0-bin.zip`，对应 `D:\Android\gradle-9.6.0-bin.zip`。其他电脑需准备同版本分发包，并把 `distributionUrl` 改成本机对应的文件 URI。
3. 在工程根目录运行下列 PowerShell 命令。默认生成 `app\build\outputs\apk\debug\app-debug.apk`。

   ```powershell
   .\gradlew.bat --version
   .\gradlew.bat :app:assembleDebug
   Get-ChildItem '.\app\build\outputs\apk\debug' -Filter '*.apk'
   ```

4. 在 Android Studio 选择真机运行，或在设备开启 USB 调试后使用 `adb install -r .\app\build\outputs\apk\debug\app-debug.apk`。首次打开时授予相机权限。
5. 保持画面中只有一张正脸，待活体通过后点击「注册本人」。注册后保持入镜，观察「已注册用户」或「未知人员」及相似度。更换测试对象时，可点击「删除模板」后重新注册。

## 模式与调试

[MainActivity.kt](app/src/main/java/com/example/osfacelab/MainActivity.kt) 中的 `useRemoteScrfd` 为 `true` 时启用 AIDL 双进程推理，为 `false` 时在主进程的后台线程推理。`frameCapacity` 是帧处理信号量的许可上限，默认 `1`，限流对照使用 `1` 与 `2`。每次修改后重新构建并安装，打开「系统运行状态」确认进程模式和许可总数。

| Logcat 标签或 Trace 区段 | 用途 |
| --- | --- |
| `FACE_BINDER` | 验证 UI 与服务 PID、跨进程推理、断连和主动重连 |
| `FACE_IO` | 记录抽样帧的相机回调、入队、工作线程启动、结果就绪和 UI 回写。双进程模式另记录 IPC 及服务侧起止时间 |
| `FACE_PERF` | 用 `mode` 区分单、双进程。`latencyMs` 为该分析帧从回调到结果就绪的耗时 |
| `SCRFD_CONFIG` | 线程对照实验的临时配置日志，记录 `pid` 和 `intraOpThreads`。启动时记录 PID 和 SCRFD 算子内线程数，交付默认值为 1。复现实验时在 `ScrfdDetector.kt` 创建会话前设置 `setIntraOpNumThreads(1)` 或 `setIntraOpNumThreads(2)` 并加上此日志，将其 PID 与采样窗口内 `FACE_BINDER` 的 `inferencePid` 配对 |
| `OSFaceLab.analyze` | Android Studio Profiler 的 System Trace 中用于定位后台帧分析区段 |

原始实验日志保存在本地工程的 `perf/` 目录，包括单／双进程日志、容量 1／2 限流对照及 SCRFD 算子内线程数对照。对照时固定设备、进程模式（容量或线程数对照时）、抽帧策略、预览方向和入镜条件，每轮采集约 30 秒。性能统计使用 `BEGIN`／`END` 范围内的分析帧，System Trace 用于解释调度与等待。排队时间采用 `(workerNs - queuedNs) / 1,000,000`，单位为毫秒。

现有结果来自单台真机和有限测试条件。实验 FPS 代表实际处理的分析帧速率，受抽帧和限流影响。活体与识别结果仅用于课程演示，使用服务进程终止验证了断连重绑，尚未验证服务进程存活时单次同步 Binder 调用长时间阻塞的处理。
