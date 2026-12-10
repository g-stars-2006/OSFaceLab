package com.example.osfacelab
import android.graphics.RectF
import android.graphics.BitmapFactory
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Process
import android.os.RemoteException
import android.os.Trace
import android.util.Log
import android.view.ViewOutlineProvider
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.camera.view.transform.OutputTransform
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Surface
import androidx.compose.material3.TextButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnLayout
import com.example.osfacelab.ui.theme.OSFaceLabTheme
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicBoolean

@androidx.annotation.OptIn(androidx.camera.view.TransformExperimental::class)
class MainActivity : ComponentActivity() {
    private val frameExecutor = Executors.newSingleThreadExecutor { task ->
        Thread(task, "camera-frame-analysis")
    }

    private val cameraCallbackExecutor = Executors.newSingleThreadExecutor { task ->
        Thread(task, "camera-frame-callback")
    }
    private val frameCapacity = 1
    private val framePermits = Semaphore(frameCapacity)
    private val frameSubmissionLock = Any()
    private var framePipelineClosing = false
    private val droppedFrames = AtomicLong()
    private val completedFrames = AtomicLong()
    private val binderCalls = AtomicLong()
    private val showSystemStatus = mutableStateOf(false)
    private val serviceStatus = mutableStateOf("未连接")
    private val frameStatus = mutableStateOf("等待相机帧")
    private val ioStatus = mutableStateOf("等待分析结果")

    private val frameCount = mutableStateOf(0L)
    private var miniFasDetector: MiniFasDetector? = null

    private var consecutiveLiveResults = 0

    private val liveResult = mutableStateOf<MiniFasDetector.Result?>(null)

    private fun updateLiveResult(result: MiniFasDetector.Result?) {
        runOnUiThread {
            if (!isDestroyed) {
                liveResult.value = result
            }
        }
    }

    private val status = mutableStateOf("等待相机权限")
    private val faces = mutableStateOf<List<ScrfdFace>>(emptyList())
    private val inferenceMs = mutableStateOf<Double?>(null)

    private lateinit var previewView: PreviewView
    private var cameraProvider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var imageAnalysis: ImageAnalysis? = null

    // 在相机分析线程上初始化、使用和关闭检测器。
    private var detector: ScrfdDetector? = null
    private var recognizer: EdgeFaceRecognizer? = null
    private val registerRequested = AtomicBoolean(false)
    private val recognitionText = mutableStateOf("等待人脸")
    private var receivedFrames = 0L
    @Volatile
    private var detectionFailed = false

    private val sourceTransformFactory = ImageProxyTransformFactory().apply {
        setUsingRotationDegrees(true)
    }

    private val serviceHandler = Handler(Looper.getMainLooper())
    private var serviceClientStarted = false
    private var rebindAttempts = 0

    private val retryServiceBinding = Runnable {
        if (serviceClientStarted && remoteFaceService == null) {
            if (rebindAttempts >= 3) {
                releaseFaceServiceBinding()
                serviceStatus.value = "重连超时，请退出后重新进入"
                Log.w("FACE_BINDER", "AI 服务重连超时，已尝试 $rebindAttempts 次")
            } else {
                rebindAttempts++
                releaseFaceServiceBinding()
                Log.i("FACE_BINDER", "AI 服务主动重连 attempt=$rebindAttempts uiPid=${Process.myPid()}")
                bindFaceService()
            }
        }
    }

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            status.value = "请在系统设置中允许相机权限，再重新打开 App"
        }
    }

    private var faceServiceBound = false
    private val useRemoteScrfd = true

    @Volatile
    private var remoteFaceService: IFaceInferenceService? = null

    private data class FrameDetection(
        val faces: List<ScrfdFace>,
        val inferenceMs: Double,
        val live: MiniFasDetector.Result? = null,
        val recognitionMessage: String? = null,
        val remoteTiming: RemoteTiming? = null
    )

    private data class RemoteTiming(
        val callStartNs: Long,
        val callEndNs: Long,
        val serviceStartNs: Long,
        val serviceEndNs: Long,
        val serviceThread: String
    )
    private val faceServiceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
            if (!serviceClientStarted || !faceServiceBound) return
            val service = IFaceInferenceService.Stub.asInterface(binder)
            serviceHandler.removeCallbacks(retryServiceBinding)
            rebindAttempts = 0
            remoteFaceService = service
            serviceStatus.value = "已连接，正在读取 PID"

            Thread({
                try {
                    val uiPid = Process.myPid()
                    val servicePid = service.getServicePid()
                    runOnUiThread {
                        if (!isDestroyed && remoteFaceService === service) {
                            serviceStatus.value = "已连接 · PID $servicePid"
                        }
                    }
                    Log.i(
                        "FACE_BINDER",
                        "uiPid=$uiPid, servicePid=$servicePid, crossProcess=${uiPid != servicePid}"
                    )
                   // testRemoteScrfdFrame(service, servicePid)
                } catch (error: Exception) {
                    Log.e("FACE_BINDER", "远程 SCRFD 测试失败", error)
                }
            }, "face-binder-check").start()
        }

        override fun onServiceDisconnected(name: ComponentName) {
            handleFaceServiceDisconnect("AI 服务连接断开")
        }

        override fun onBindingDied(name: ComponentName) {
            handleFaceServiceDisconnect("AI 服务绑定失效")
        }
    }
    private fun testRemoteScrfdFrame(
        service: IFaceInferenceService,
        expectedServicePid: Int
    ) {
        val original = assets.open("test_face.jpg").use { input ->
            BitmapFactory.decodeStream(input)
        } ?: error("无法解码 test_face.jpg")

        val jpeg = try {
            val scale = minOf(1.0, 640.0 / maxOf(original.width, original.height))
            val width = (original.width * scale).toInt().coerceAtLeast(1)
            val height = (original.height * scale).toInt().coerceAtLeast(1)
            val resized = Bitmap.createScaledBitmap(original, width, height, true)

            try {
                ByteArrayOutputStream().use { output ->
                    check(resized.compress(Bitmap.CompressFormat.JPEG, 80, output)) {
                        "JPEG 编码失败"
                    }
                    output.toByteArray()
                }
            } finally {
                if (resized !== original) resized.recycle()
            }
        } finally {
            original.recycle()
        }

        check(jpeg.size <= 256 * 1024) { "测试 JPEG 超过 256 KiB" }

        val start = SystemClock.elapsedRealtimeNanos()
        val result = service.detectFrame(jpeg, false)
        val callMs = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000.0

        check(result.getBoolean("ok")) {
            result.getString("error") ?: "远程帧检测失败"
        }

        val inferencePid = result.getInt("inferencePid")
        check(inferencePid == expectedServicePid && inferencePid != Process.myPid()) {
            "推理进程不符合预期：inferencePid=$inferencePid"
        }

        val faceCount = result.getInt("faceCount")
        val data = checkNotNull(result.getFloatArray("faceData"))
        check(data.size == faceCount * 15) { "人脸坐标数据长度异常" }

        Log.i(
            "FACE_BINDER",
            "SCRFD_FRAME status=OK, inferencePid=$inferencePid, faces=$faceCount, " +
                    "image=${result.getInt("width")}x${result.getInt("height")}, " +
                    "inferenceMs=${result.getDouble("inferenceMs")}, callMs=$callMs"
        )

        repeat(faceCount) { index ->
            val offset = index * 15
            val box = data.copyOfRange(offset, offset + 4)
            val points = data.copyOfRange(offset + 4, offset + 14)

            Log.i(
                "FACE_BINDER",
                "SCRFD_FRAME face=${index + 1}, box=${box.contentToString()}, " +
                        "points=${points.contentToString()}, score=${data[offset + 14]}"
            )
        }
    }
    private fun bindFaceService() {
        serviceStatus.value = if (rebindAttempts == 0) "正在连接" else "正在重连（$rebindAttempts/3）"
        val bindingAccepted = bindService(
            Intent(this, FaceInferenceService::class.java),
            faceServiceConnection,
            Context.BIND_AUTO_CREATE
        )
        // 只要 bindService 正常返回，就在停止或重试时清理本次绑定请求。
        faceServiceBound = true
        if (!bindingAccepted) {
            Log.w("FACE_BINDER", "无法绑定 AI 服务")
        }
        scheduleFaceServiceRetry(5_000L)
    }

    private fun scheduleFaceServiceRetry(delayMs: Long) {
        serviceHandler.removeCallbacks(retryServiceBinding)
        if (serviceClientStarted) {
            serviceHandler.postDelayed(retryServiceBinding, delayMs)
        }
    }

    private fun handleFaceServiceDisconnect(reason: String) {
        if (!serviceClientStarted || !faceServiceBound) return
        remoteFaceService = null
        serviceStatus.value = "已断开，等待重连"
        Log.w("FACE_BINDER", "$reason uiPid=${Process.myPid()}")
        scheduleFaceServiceRetry(3_000L)
    }

    private fun releaseFaceServiceBinding() {
        remoteFaceService = null
        if (faceServiceBound) {
            faceServiceBound = false
            unbindService(faceServiceConnection)
        }
    }

    override fun onStart() {
        super.onStart()
        if (!useRemoteScrfd) return
        serviceClientStarted = true
        rebindAttempts = 0
        bindFaceService()
    }

    override fun onStop() {
        serviceClientStarted = false
        serviceHandler.removeCallbacks(retryServiceBinding)
        releaseFaceServiceBinding()
        serviceStatus.value = "未连接"
        super.onStop()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        Thread({
            try {
                MiniFasStaticTest.run(applicationContext)
            } catch (error: Exception) {
                Log.e("MINIFAS_TEST", "活体静态对照失败", error)
            }
        }, "minifas-static-test").start()

        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        previewView = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = if (landscape) PreviewView.ScaleType.FIT_CENTER else PreviewView.ScaleType.FILL_CENTER
            outlineProvider = ViewOutlineProvider.BOUNDS
            clipToOutline = true
        }

        setContent {
            OSFaceLabTheme {
                Scaffold(
                    modifier = Modifier.fillMaxSize(),
                    bottomBar = {
                        if (!landscape) {
                            Surface {
                                Button(
                                    onClick = { showSystemStatus.value = true },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .navigationBarsPadding()
                                        .padding(horizontal = 12.dp, vertical = 8.dp)
                                ) {
                                    Text("系统运行状态")
                                }
                            }
                        }
                    }
                ) { innerPadding ->
                    val content = Modifier
                        .fillMaxSize()
                        .padding(innerPadding)
                        .padding(12.dp)

                    if (landscape) {
                        Row(content, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            Column(Modifier.weight(0.36f).fillMaxHeight()) {
                                Button(
                                    onClick = { showSystemStatus.value = !showSystemStatus.value },
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Text(if (showSystemStatus.value) "收起系统状态" else "系统运行状态")
                                }
                                Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                                    if (showSystemStatus.value) SystemStatusDetails()
                                    FaceControls()
                                }
                            }
                            CameraPreview(Modifier.weight(0.64f).fillMaxHeight())
                        }
                    } else {
                        Column(content) {
                            FaceControls()
                            CameraPreview(Modifier.fillMaxWidth().weight(1f))
                        }
                        if (showSystemStatus.value) {
                            AlertDialog(
                                onDismissRequest = { showSystemStatus.value = false },
                                title = { Text("系统运行状态") },
                                text = {
                                    Column(Modifier.verticalScroll(rememberScrollState())) {
                                        SystemStatusDetails()
                                    }
                                },
                                confirmButton = {
                                    TextButton(onClick = { showSystemStatus.value = false }) {
                                        Text("关闭")
                                    }
                                }
                            )
                        }
                    }
                }
            }
        }

        if (
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    @Composable
    private fun FaceControls() {
        Text(status.value)
        Text("已分析帧数：${frameCount.value}")
        Text(recognitionText.value)

        val live = liveResult.value
        Text(
            text = if (live == null) {
                "活体检测：等待单张人脸"
            } else {
                String.format(
                    Locale.US,
                    "活体类别 %d · 真人分数 %.3f · 推理 %.1f ms",
                    live.category,
                    live.liveScore,
                    live.inferenceMs
                )
            }
        )

        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Button(
                onClick = {
                    registerRequested.set(true)
                    recognitionText.value = "请正对前摄，正在采集注册特征"
                }
            ) {
                Text("注册本人")
            }

            Button(
                onClick = {
                    if (useRemoteScrfd) {
                        deleteRemoteTemplate()
                    } else {
                        registerRequested.set(false)

                        frameExecutor.execute {
                            val message = try {
                                val activeRecognizer = recognizer
                                    ?: EdgeFaceRecognizer(applicationContext).also {
                                        recognizer = it
                                    }

                                activeRecognizer.deleteTemplate()
                                consecutiveLiveResults = 0
                                "模板已删除"
                            } catch (error: Exception) {
                                Log.e("OSFaceLab", "本地删除模板失败", error)
                                "删除模板失败，请查看 Logcat"
                            }

                            runOnUiThread {
                                if (!isDestroyed) {
                                    recognitionText.value = message
                                }
                            }
                        }
                    }
                }
            ) {
                Text("删除模板")
            }
        }

        inferenceMs.value?.let { elapsed ->
            val score = faces.value.firstOrNull()?.score
            val scoreText = score?.let {
                String.format(Locale.US, "%.3f", it)
            } ?: "—"
            val timeText = String.format(Locale.US, "%.1f", elapsed)
            Text("人脸：${faces.value.size}  最高置信度：$scoreText")
            Text("ONNX 推理：$timeText ms")
        }
    }

    @Composable
    private fun SystemStatusDetails() {
        Text("UI 进程 PID ${Process.myPid()} · ${Thread.currentThread().name}")
        Text(if (useRemoteScrfd) "AI 服务：${serviceStatus.value}" else "单进程模式")
        Text(frameStatus.value)
        Text(ioStatus.value)
    }

    @Composable
    private fun CameraPreview(modifier: Modifier) {
        Box(modifier.clipToBounds().background(Color.Black)) {
            AndroidView(
                factory = { previewView },
                modifier = Modifier.fillMaxSize()
            )
            Canvas(Modifier.matchParentSize()) {
                for (face in faces.value) {
                    val box = face.box
                    drawRect(
                        color = Color.Green,
                        topLeft = Offset(box.left, box.top),
                        size = Size(box.width(), box.height()),
                        style = Stroke(width = 2.dp.toPx())
                    )
                    for (index in face.points.indices step 2) {
                        drawCircle(
                            color = Color.Red,
                            radius = 3.dp.toPx(),
                            center = Offset(
                                face.points[index],
                                face.points[index + 1]
                            )
                        )
                    }
                }
            }
        }
    }

    private fun startCamera() {
        status.value = "正在启动前置摄像头"

        previewView.doOnLayout {
            if (isDestroyed) return@doOnLayout
            val providerFuture = ProcessCameraProvider.getInstance(this)

            providerFuture.addListener({
                if (isDestroyed) return@addListener

                try {
                    val provider = providerFuture.get()
                    val frontCamera = CameraSelector.DEFAULT_FRONT_CAMERA
                    if (!provider.hasCamera(frontCamera)) {
                        status.value = "当前设备没有可用的前置摄像头"
                        return@addListener
                    }

                    val viewPort = checkNotNull(previewView.viewPort) {
                        "相机预览尚未完成布局"
                    }
                    val displayRotation = previewView.display?.rotation ?: android.view.Surface.ROTATION_0
                    val cameraPreview = Preview.Builder()
                        .setTargetRotation(displayRotation)
                        .build()
                        .apply {
                            setSurfaceProvider(previewView.surfaceProvider)
                        }
                    val analysis = ImageAnalysis.Builder()
                        .setTargetRotation(displayRotation)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    cameraProvider = provider
                    preview = cameraPreview
                    imageAnalysis = analysis
                    analysis.setAnalyzer(cameraCallbackExecutor, ::onCameraFrame)

                    val useCases = UseCaseGroup.Builder()
                        .setViewPort(viewPort)
                        .addUseCase(cameraPreview)
                        .addUseCase(analysis)
                        .build()

                    provider.bindToLifecycle(this, frontCamera, useCases)
                    status.value = "前置摄像头已启动"
                } catch (error: Exception) {
                    Log.e("OSFaceLab", "相机启动失败", error)
                    status.value = "相机启动失败：${error.message}"
                }
            }, ContextCompat.getMainExecutor(this))
        }
    }
    private fun deleteRemoteTemplate() {
        registerRequested.set(false)

        frameExecutor.execute {
            val service = remoteFaceService
            val message = if (service == null) {
                "AI 服务尚未连接，请稍后再试"
            } else {
                try {
                    service.deleteTemplate()
                } catch (error: android.os.RemoteException) {
                    Log.e("FACE_BINDER", "删除模板 Binder 调用失败", error)
                    "删除模板失败，请稍后再试"
                }
            }

            runOnUiThread {
                if (!isDestroyed) {
                    recognitionText.value = message
                }
            }
        }
    }
    private fun detectRemoteFrame(
        upright: Bitmap,
        service: IFaceInferenceService,
        frameNumber: Long,
        register: Boolean
    ): FrameDetection {
        val encodeStart = SystemClock.elapsedRealtimeNanos()

        val scale = minOf(1.0, 640.0 / maxOf(upright.width, upright.height))
        val width = (upright.width * scale).toInt().coerceAtLeast(1)
        val height = (upright.height * scale).toInt().coerceAtLeast(1)
        val resized = Bitmap.createScaledBitmap(upright, width, height, true)

        val jpeg = try {
            ByteArrayOutputStream().use { output ->
                check(resized.compress(Bitmap.CompressFormat.JPEG, 80, output)) {
                    "JPEG 编码失败"
                }
                output.toByteArray()
            }
        } finally {
            if (resized !== upright) resized.recycle()
        }

        check(jpeg.isNotEmpty() && jpeg.size <= 256 * 1024) {
            "相机帧 JPEG 大小异常：${jpeg.size} 字节"
        }

        val callStart = SystemClock.elapsedRealtimeNanos()
        binderCalls.incrementAndGet()
        val reply = service.detectFrame(jpeg, register)
        val callEnd = SystemClock.elapsedRealtimeNanos()
        val callMs = elapsedMs(callStart, callEnd)
        val encodeMs = (callStart - encodeStart) / 1_000_000.0

        check(reply.getBoolean("ok")) {
            reply.getString("error") ?: "远程 SCRFD 推理失败"
        }

        val inferencePid = reply.getInt("inferencePid")
        check(inferencePid > 0 && inferencePid != Process.myPid()) {
            "远程推理 PID 异常：$inferencePid"
        }

        val remoteWidth = reply.getInt("width")
        val remoteHeight = reply.getInt("height")
        check(remoteWidth == width && remoteHeight == height) {
            "服务端图像尺寸与发送尺寸不一致"
        }

        val faceCount = reply.getInt("faceCount")
        val data = checkNotNull(reply.getFloatArray("faceData"))
        check(data.size % 15 == 0 && faceCount == data.size / 15) {
            "远程人脸坐标数据长度异常"
        }

        val scaleX = upright.width.toFloat() / remoteWidth
        val scaleY = upright.height.toFloat() / remoteHeight

        val detectedFaces = List(faceCount) { index ->
            val offset = index * 15
            val box = RectF(
                data[offset] * scaleX,
                data[offset + 1] * scaleY,
                data[offset + 2] * scaleX,
                data[offset + 3] * scaleY
            )
            val points = FloatArray(10) { pointIndex ->
                val coordinate = data[offset + 4 + pointIndex]
                coordinate * if (pointIndex % 2 == 0) scaleX else scaleY
            }

            ScrfdFace(
                box = box,
                points = points,
                score = data[offset + 14]
            )
        }

        val modelMs = reply.getDouble("inferenceMs")
        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "SCRFD_LIVE uiPid=${Process.myPid()}, inferencePid=$inferencePid, " +
                        "faces=$faceCount, jpegBytes=${jpeg.size}, " +
                        "encodeMs=$encodeMs, inferenceMs=$modelMs, callMs=$callMs"
            )
        }
        val live = if (reply.getBoolean("hasLiveResult")) {
            MiniFasDetector.Result(
                category = reply.getInt("liveCategory"),
                liveScore = reply.getDouble("liveScore"),
                inferenceMs = reply.getDouble("liveInferenceMs")
            )
        } else {
            null
        }

        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "MINIFAS_REMOTE uiPid=${Process.myPid()}, inferencePid=$inferencePid, " +
                        "faces=$faceCount, live=$live"
            )
        }

        val recognitionMessage = reply.getString("recognitionMessage")

        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "EDGEFACE_REMOTE inferencePid=$inferencePid, result=$recognitionMessage"
            )
        }

        val timing = RemoteTiming(
            callStart, callEnd,
            reply.getLong("pipelineStartNs"), reply.getLong("pipelineEndNs"),
            reply.getString("inferenceThread").orEmpty()
        )
        return FrameDetection(detectedFaces, modelMs, live, recognitionMessage, timing)
    }
    private fun publishFrameStatus() {
        runOnUiThread {
            if (!isDestroyed) {
                val available = framePermits.availablePermits()
                frameStatus.value = "许可 $available/$frameCapacity · 在途 ${frameCapacity - available} · " +
                    "完成 ${completedFrames.get()} · 限流丢弃 ${droppedFrames.get()} · IPC ${binderCalls.get()}"
            }
        }
    }

    private fun onCameraFrame(image: ImageProxy) {
        val callbackNs = SystemClock.elapsedRealtimeNanos()
        val count = ++receivedFrames
        if (count == 1L || count % 10L == 0L) {
            runOnUiThread {
                if (!isDestroyed) frameCount.value = count
            }
        }
        if (count % 5L != 0L || detectionFailed) {
            image.close()
            return
        }
        if (!framePermits.tryAcquire()) {
            try {
                image.close()
            } finally {
                droppedFrames.incrementAndGet()
                publishFrameStatus()
            }
            return
        }

        var bitmapToRecycle: Bitmap? = null
        var submitted = false
        try {
            val source: OutputTransform
            val rotation: Int
            val bitmap: Bitmap
            try {
                source = sourceTransformFactory.getOutputTransform(image)
                rotation = image.imageInfo.rotationDegrees
                bitmap = image.toBitmap()
                bitmapToRecycle = bitmap
            } finally {
                image.close()
            }

            synchronized(frameSubmissionLock) {
                if (framePipelineClosing) return
                val queuedNs = SystemClock.elapsedRealtimeNanos()
                frameExecutor.execute {
                    try {
                        analyze(bitmap, source, rotation, count, callbackNs, queuedNs)
                    } finally {
                        try {
                            bitmap.recycle()
                        } finally {
                            framePermits.release()
                            publishFrameStatus()
                        }
                    }
                }
                submitted = true
            }
            publishFrameStatus()
        } catch (error: Exception) {
            Log.e("FACE_IO", "frame=$count status=capture_error callbackNs=$callbackNs", error)
        } finally {
            if (!submitted) {
                try {
                    bitmapToRecycle?.recycle()
                } finally {
                    framePermits.release()
                    publishFrameStatus()
                }
            }
        }
    }

    private fun elapsedMs(startNs: Long, endNs: Long): Double =
        (endNs - startNs) / 1_000_000.0

    private fun analyze(
        bitmap: Bitmap,
        source: OutputTransform,
        rotation: Int,
        count: Long,
        callbackNs: Long,
        queuedNs: Long
    ) {
        if (detectionFailed) return
        val workerNs = SystemClock.elapsedRealtimeNanos()
        val workerThread = Thread.currentThread().name
        var upright = bitmap
        Trace.beginSection("OSFaceLab.analyze")
        try {
            if (rotation != 0) {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                upright = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            }
            val modelStartNs = SystemClock.elapsedRealtimeNanos()

            val register = registerRequested.getAndSet(false)

            val detection = if (useRemoteScrfd) {
                try {
                    val service = checkNotNull(remoteFaceService) {
                        "AI 服务尚未连接"
                    }
                    detectRemoteFrame(
                        upright,
                        service,
                        frameNumber = count,
                        register = register
                    )
                } catch (error: Exception) {
                    consecutiveLiveResults = 0
                    registerRequested.set(false)

                    if (count % 30L == 0L) {
                        Log.w("FACE_BINDER", "SCRFD_LIVE 本帧远程检测失败", error)
                        Log.w("FACE_IO", "frame=$count status=binder_error callbackNs=$callbackNs workerNs=$workerNs")
                    }

                    runOnUiThread {
                        if (!isDestroyed) {
                            faces.value = emptyList()
                            liveResult.value = null
                            inferenceMs.value = null
                            recognitionText.value = "远程检测暂不可用，请稍候"
                        }
                    }
                    return
                }
            } else {
                val activeDetector = detector ?: ScrfdDetector(applicationContext)
                    .also { detector = it }
                val local = activeDetector.detect(upright)
                FrameDetection(local.faces, local.inferenceMs)
            }

            val live = if (useRemoteScrfd) {
                detection.live
            } else {
                try {
                    detection.faces.singleOrNull()?.let { face ->
                        val activeMiniFas = miniFasDetector
                            ?: MiniFasDetector(applicationContext).also {
                                miniFasDetector = it
                            }

                        activeMiniFas.detect(upright, android.graphics.RectF(face.box))
                    }
                } catch (error: Exception) {
                    Log.e("MINIFAS_LIVE", "实时活体推理失败", error)
                    null
                }
            }

            Log.i("MINIFAS_LIVE", "faces=${detection.faces.size}, live=$live")
            updateLiveResult(live)

            val currentFramePassed = detection.faces.size == 1 &&
                    live != null &&
                    live.category == 1 &&
                    live.liveScore >= 0.80

            consecutiveLiveResults = if (currentFramePassed) {
                (consecutiveLiveResults + 1).coerceAtMost(3)
            } else {
                0
            }

            val message = when {
                useRemoteScrfd ->
                    detection.recognitionMessage ?: "等待远程匹配结果"

                consecutiveLiveResults < 3 && register ->
                    "本次未注册，请正对前摄，等待活体通过后重试"

                consecutiveLiveResults < 3 ->
                    "等待活体通过（$consecutiveLiveResults/3）"

                else -> try {
                    val active = recognizer ?: EdgeFaceRecognizer(applicationContext)
                        .also { recognizer = it }
                    active.analyze(upright, detection.faces, register)
                } catch (error: Exception) {
                    Log.e("OSFaceLab", "实时身份识别失败", error)
                    "识别失败，请查看 Logcat"
                }
            }
            val readyNs = SystemClock.elapsedRealtimeNanos()
            val completed = completedFrames.incrementAndGet()
            val mode = if (useRemoteScrfd) "remote" else "local"
            Log.i("FACE_PERF", "mode=$mode frame=$count latencyMs=${elapsedMs(callbackNs, readyNs)}")

            runOnUiThread {
                if (isDestroyed) return@runOnUiThread

                recognitionText.value = message
                inferenceMs.value = detection.inferenceMs
                val target = previewView.outputTransform
                if (target == null || detection.faces.isEmpty()) {
                    faces.value = emptyList()
                } else {
                    val transform = CoordinateTransform(source, target)
                    detection.faces.forEach { face ->
                        transform.mapRect(face.box)
                        transform.mapPoints(face.points)
                    }
                    faces.value = detection.faces
                }

                val uiNs = SystemClock.elapsedRealtimeNanos()
                val remote = detection.remoteTiming
                val ipcMs = remote?.let { elapsedMs(it.callStartNs, it.callEndNs) }
                val inferenceThread = remote?.serviceThread ?: workerThread
                if (showSystemStatus.value) {
                    ioStatus.value = String.format(
                        Locale.US, "排队 %.1f ms · SCRFD %.1f ms · UI %.1f ms",
                        elapsedMs(queuedNs, workerNs), detection.inferenceMs, elapsedMs(readyNs, uiNs)
                    ) + (ipcMs?.let { String.format(Locale.US, " · IPC %.1f ms", it) } ?: "") +
                        "\n推理线程 $inferenceThread"
                }

                if (completed == 1L || completed % 6L == 0L) {
                    Log.i(
                        "FACE_IO",
                        "mode=$mode frame=$count status=ok callbackNs=$callbackNs queuedNs=$queuedNs " +
                            "workerNs=$workerNs modelStartNs=$modelStartNs readyNs=$readyNs uiNs=$uiNs " +
                            "worker=$workerThread inferenceThread=$inferenceThread ui=${Thread.currentThread().name}" +
                            (remote?.let {
                                " ipcSendNs=${it.callStartNs} ipcReturnNs=${it.callEndNs}" +
                                    " serviceStartNs=${it.serviceStartNs} serviceEndNs=${it.serviceEndNs}"
                            } ?: "")
                    )
                }
            }
        } catch (error: Exception) {
            detectionFailed = true
            Log.e("FACE_IO", "frame=$count status=analysis_error workerNs=$workerNs", error)
            runOnUiThread {
                if (!isDestroyed) {
                    faces.value = emptyList()
                    inferenceMs.value = null
                    status.value = "人脸检测失败，请查看 Logcat"
                }
            }
        } finally {
            try {
                if (upright !== bitmap) upright.recycle()
            } finally {
                Trace.endSection()
            }
        }
    }

    override fun onDestroy() {
        synchronized(frameSubmissionLock) {
            framePipelineClosing = true
        }
        imageAnalysis?.clearAnalyzer()
        cameraCallbackExecutor.shutdown()
        val cameraPreview = preview
        val analysis = imageAnalysis
        if (cameraPreview != null && analysis != null) {
            cameraProvider?.unbind(cameraPreview, analysis)
        }

        frameExecutor.execute {
            try {
                detector?.close()
            } finally {
                try {
                    recognizer?.close()
                } finally {
                    miniFasDetector?.close()
                    miniFasDetector = null
                }
            }
        }
        frameExecutor.shutdown()
        super.onDestroy()
    }
}