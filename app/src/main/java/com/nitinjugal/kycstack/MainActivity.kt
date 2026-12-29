package com.nitinjugal.kycstack

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import com.nitinjugal.kycstack.ui.components.MadeInBharatFooter
import com.nitinjugal.kycstack.ui.components.VeriSightSplashScreen
import com.nitinjugal.kycstack.ui.theme.KycTypography
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.File

private val BgDark = Color(0xFF070C18)
private val CardDark = Color(0xFF0F172A)
private val CardElevated = Color(0xFF131D33)
private val BorderDark = Color(0xFF1E293B)
private val AccentBlue = Color(0xFF38BDF8)
private val GreenOk = Color(0xFF22C55E)
private val AmberWarn = Color(0xFFF59E0B)
private val RedErr = Color(0xFFEF4444)
private val TextMain = Color(0xFFF1F5F9)
private val TextMuted = Color(0xFF94A3B8)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val sharedUri: Uri? = if (intent?.action == android.content.Intent.ACTION_SEND) {
            if (android.os.Build.VERSION.SDK_INT >= 33) {
                intent.getParcelableExtra(android.content.Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(android.content.Intent.EXTRA_STREAM)
            }
        } else {
            intent?.data
        }
        val autoRun = intent?.getBooleanExtra("auto_run_audit", false) ?: false
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    background = BgDark,
                    surface = CardDark,
                    primary = AccentBlue,
                    onBackground = TextMain,
                    onSurface = TextMain
                ),
                typography = KycTypography,
            ) {
                Surface(modifier = Modifier.fillMaxSize(), color = BgDark) {
                    KycOfflineScreen(initialSharedUri = sharedUri, autoRunAudit = autoRun)
                }
            }
        }
    }
}

@Composable
fun KycOfflineScreen(
    initialSharedUri: Uri? = null,
    autoRunAudit: Boolean = false,
    vm: KycViewModel = viewModel()
) {
    val ctx = LocalContext.current
    var cameraTarget by remember { mutableStateOf("single") }
    var tempCameraUri by remember { mutableStateOf<Uri?>(null) }
    var showLibsInspector by remember { mutableStateOf(false) }
    var showRawJson by remember { mutableStateOf(false) }

    LaunchedEffect(initialSharedUri) {
        if (initialSharedUri != null && vm.singleUri == null) {
            vm.inputMode = AuditInputMode.SINGLE_COMBINED
            vm.setSinglePhoto(initialSharedUri)
            if (autoRunAudit) {
                vm.identifyFaces()
            }
        }
    }

    val singlePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.setSinglePhoto(uri)
    }
    val refPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.setRefPhoto(uri)
    }
    val probePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.setProbePhoto(uri)
    }
    val cameraLauncher = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        if (ok && tempCameraUri != null) {
            when (cameraTarget) {
                "ref" -> vm.setRefPhoto(tempCameraUri!!)
                "probe" -> vm.setProbePhoto(tempCameraUri!!)
                else -> vm.setSinglePhoto(tempCameraUri!!)
            }
        }
    }
    val camPermLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted && tempCameraUri != null) cameraLauncher.launch(tempCameraUri!!)
    }

    fun launchCamera(target: String) {
        cameraTarget = target
        val f = File(ctx.cacheDir, "kyc_cam_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", f)
        tempCameraUri = uri
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            cameraLauncher.launch(uri)
        } else {
            camPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    Crossfade(
        targetState = vm.startupReady,
        animationSpec = tween(durationMillis = 320),
        label = "verisight_splash_crossfade"
    ) { ready ->
        if (!ready) {
            VeriSightSplashScreen(
                progress = vm.startupProgress,
                stageLabel = vm.startupStage,
                errorMessage = vm.startupError,
                onRetry = { vm.runStartupSequence() }
            )
            return@Crossfade
        }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BgDark)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        // Persistent Responsive Header
        val currentStep = when {
            vm.auditResult != null -> 3
            vm.pickerFaces.isNotEmpty() -> 2
            else -> 1
        }
        val hasSession = vm.singleUri != null || vm.refUri != null || vm.probeUri != null || vm.auditResult != null
        TopHeaderBar(
            statusText = vm.statusText,
            isBusy = vm.isBusy,
            currentStep = currentStep,
            relearnState = vm.relearnState,
            telemetry = vm.telemetry,
            showLibsInspector = showLibsInspector,
            showNewAudit = hasSession,
            onNewAudit = { vm.resetSession() },
            onToggleLibs = {
                vm.refreshTelemetry()
                showLibsInspector = !showLibsInspector
            }
        )

        // Expandable Live Libs, Models, RAM & Execution Log Inspector
        AnimatedVisibility(visible = showLibsInspector) {
            LiveLibsInspectorPanel(
                telemetry = vm.telemetry,
                onToggleNnapi = { vm.toggleNnapi(it) },
                onToggleGfpgan = { vm.toggleGfpganViewer(it) },
                onReclaimRam = { vm.manualReclaimRam() },
                onRefresh = { vm.refreshTelemetry() },
                onClose = { showLibsInspector = false }
            )
        }

        // Live Progress Bar & Cancel during Detection/Comparison
        AnimatedVisibility(visible = vm.isBusy) {
            ProcessingBanner(
                stage = vm.telemetry.activeStage,
                activeModel = vm.telemetry.activeModelName,
                latestLog = vm.telemetry.logs.lastOrNull() ?: vm.statusText,
                onCancel = { vm.cancelActiveJob() }
            )
        }

        val availableModelsCount = vm.telemetry.models.count { it.isAvailable }
        AnimatedVisibility(visible = availableModelsCount == 0 && !vm.isBusy) {
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = Color(0xFF1F1707),
                border = BorderStroke(1.dp, AmberWarn.copy(alpha = 0.45f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("!", fontWeight = FontWeight.Bold, color = AmberWarn, fontSize = 14.sp)
                    Text(
                        text = "0/8 ONNX weights bundled (excluded from git). Copy the 8 FP32 .onnx files into app/src/main/assets/models/ to run offline inference.",
                        fontSize = 11.sp,
                        color = Color(0xFFFDE68A),
                        lineHeight = 15.sp,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        // Adaptive Layout: Split-Screen Workbench on Wide/Landscape (>=840dp) vs Stacked on Portrait
        BoxWithConstraints(modifier = Modifier.weight(1f).fillMaxWidth()) {
            val isWide = maxWidth >= 840.dp && maxWidth >= maxHeight
            val res = vm.auditResult
            val activePair = res?.pairs?.getOrNull(vm.activePairIndex)
            val profA = activePair?.let { p -> res.profiles.firstOrNull { it.faceId == p.faceAId } }
            val profB = activePair?.let { p -> res.profiles.firstOrNull { it.faceId == p.faceBId } }

            if (isWide) {
                Row(
                    modifier = Modifier.fillMaxSize(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    // LEFT PANE: Controls, Picker, Verdict, Pair Tabs, Variance-First Table
                    LazyColumn(
                        modifier = Modifier.weight(0.55f).fillMaxHeight(),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                        contentPadding = PaddingValues(bottom = 16.dp)
                    ) {
                        item {
                            InputControlsCard(
                                vm = vm,
                                onPickSingle = { singlePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                                onCamSingle = { launchCamera("single") },
                                onPickRef = { refPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                                onCamRef = { launchCamera("ref") },
                                onPickProbe = { probePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                                onCamProbe = { launchCamera("probe") }
                            )
                        }
                        if (vm.pickerFaces.isNotEmpty()) {
                            item { FacePickerCard(vm) }
                        }
                        if (res != null) {
                            item {
                                VerdictBannerCard(
                                    res = res,
                                    activePair = activePair,
                                    vm = vm,
                                    onJumpZone = { vm.selectedZoneKey = it }
                                )
                            }
                            if (res.pairs.size > 1) {
                                item {
                                    PairTabsRow(
                                        pairs = res.pairs,
                                        activeIndex = vm.activePairIndex,
                                        onSelect = { vm.activePairIndex = it }
                                    )
                                }
                            }
                            if (activePair != null && profA != null && profB != null) {
                                item {
                                    ForensicBreakdownCard(
                                        pair = activePair,
                                        profA = profA,
                                        profB = profB,
                                        selectedZoneKey = vm.selectedZoneKey,
                                        onSelectZone = { vm.selectedZoneKey = it }
                                    )
                                }
                            }
                            item {
                                RawJsonAuditCard(
                                    rawJson = res.rawJson,
                                    expanded = showRawJson,
                                    onToggle = { showRawJson = !showRawJson }
                                )
                            }
                        }
                        item {
                            Box(
                                modifier = Modifier.fillMaxWidth().padding(top = 6.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                MadeInBharatFooter()
                            }
                        }
                    }

                    // RIGHT PANE: Pinned Side-by-Side 512px Zoom & Pan Comparator
                    Column(
                        modifier = Modifier.weight(0.45f).fillMaxHeight(),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        if (profA != null && profB != null) {
                            SideBySideZoomCard(
                                profA = profA,
                                profB = profB,
                                selectedZoneKey = vm.selectedZoneKey,
                                onZoneSelect = { vm.selectedZoneKey = it },
                                viewportHeightDp = 420
                            )
                        } else if (vm.annotatedPreview != null) {
                            AnnotatedMapPreviewCard(
                                bitmap = vm.annotatedPreview!!,
                                title = "Detected Faces Map (${vm.pickerFaces.size} found)",
                                modifier = Modifier.fillMaxWidth().weight(1f)
                            )
                        } else {
                            EmptyComparatorPlaceholder(modifier = Modifier.fillMaxWidth().weight(1f))
                        }
                    }
                }
            } else {
                // PORTRAIT / COMPACT: Single scrollable column
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    contentPadding = PaddingValues(bottom = 20.dp)
                ) {
                    item {
                        InputControlsCard(
                            vm = vm,
                            onPickSingle = { singlePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                            onCamSingle = { launchCamera("single") },
                            onPickRef = { refPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                            onCamRef = { launchCamera("ref") },
                            onPickProbe = { probePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                            onCamProbe = { launchCamera("probe") }
                        )
                    }
                    if (vm.pickerFaces.isNotEmpty()) {
                        item { FacePickerCard(vm) }
                    }
                    if (res != null) {
                        item {
                            VerdictBannerCard(
                                res = res,
                                activePair = activePair,
                                vm = vm,
                                onJumpZone = { vm.selectedZoneKey = it }
                            )
                        }
                        if (res.pairs.size > 1) {
                            item {
                                PairTabsRow(
                                    pairs = res.pairs,
                                    activeIndex = vm.activePairIndex,
                                    onSelect = { vm.activePairIndex = it }
                                )
                            }
                        }
                        if (profA != null && profB != null) {
                            item {
                                SideBySideZoomCard(
                                    profA = profA,
                                    profB = profB,
                                    selectedZoneKey = vm.selectedZoneKey,
                                    onZoneSelect = { vm.selectedZoneKey = it },
                                    viewportHeightDp = 280
                                )
                            }
                        }
                        if (activePair != null && profA != null && profB != null) {
                            item {
                                ForensicBreakdownCard(
                                    pair = activePair,
                                    profA = profA,
                                    profB = profB,
                                    selectedZoneKey = vm.selectedZoneKey,
                                    onSelectZone = { vm.selectedZoneKey = it }
                                )
                            }
                        }
                        item {
                            RawJsonAuditCard(
                                rawJson = res.rawJson,
                                expanded = showRawJson,
                                onToggle = { showRawJson = !showRawJson }
                            )
                        }
                    } else if (vm.annotatedPreview != null) {
                        item {
                            AnnotatedMapPreviewCard(
                                bitmap = vm.annotatedPreview!!,
                                title = "Detected Faces Map (${vm.pickerFaces.size} found)",
                                modifier = Modifier.fillMaxWidth().height(260.dp)
                            )
                        }
                    }
                    item {
                        Box(
                            modifier = Modifier.fillMaxWidth().padding(top = 8.dp, bottom = 6.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            MadeInBharatFooter()
                        }
                    }
                }
            }
        }
    }
    }
}

@Composable
private fun TopHeaderBar(
    statusText: String,
    isBusy: Boolean,
    currentStep: Int,
    relearnState: RelearnState,
    telemetry: LiveRuntimeTelemetry,
    showLibsInspector: Boolean,
    showNewAudit: Boolean,
    onNewAudit: () -> Unit,
    onToggleLibs: () -> Unit
) {
    val availModels = telemetry.models.count { it.isAvailable }
    val totalModels = telemetry.models.size.coerceAtLeast(8)
    val dotColor = when {
        isBusy -> AccentBlue
        availModels >= totalModels -> GreenOk
        else -> AmberWarn
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 9.dp),
            verticalArrangement = Arrangement.spacedBy(7.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // Sharp in-app VeriSight KYC brand mark
                    Box(
                        modifier = Modifier
                            .size(38.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .border(1.dp, AccentBlue.copy(alpha = 0.45f), RoundedCornerShape(10.dp))
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ic_launcher_background),
                            contentDescription = null,
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.Crop
                        )
                        Image(
                            painter = painterResource(id = R.drawable.ic_launcher_foreground),
                            contentDescription = "VeriSight KYC Logo",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.Fit
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(
                                "VeriSight KYC",
                                fontSize = 18.sp,
                                fontWeight = FontWeight.ExtraBold,
                                color = TextMain,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Surface(
                                color = Color(0x2222C55E),
                                shape = RoundedCornerShape(4.dp)
                            ) {
                                Text(
                                    "v1.0",
                                    fontSize = 9.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = GreenOk,
                                    modifier = Modifier.padding(horizontal = 5.dp, vertical = 1.dp)
                                )
                            }
                        }
                        Text(
                            statusText,
                            fontSize = 11.sp,
                            color = if (isBusy) AccentBlue else TextMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
                Spacer(Modifier.width(8.dp))
                Column(horizontalAlignment = Alignment.End, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        if (showNewAudit) {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = Color(0x1F38BDF8),
                                border = BorderStroke(1.dp, AccentBlue.copy(alpha = 0.6f)),
                                modifier = Modifier.clickable { onNewAudit() }
                            ) {
                                Text(
                                    "New Audit",
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = AccentBlue,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                )
                            }
                        }
                        val calibTxt = if (relearnState.confirmedSameCount + relearnState.confirmedDiffCount > 0) {
                            "Re-learn +${relearnState.confirmedSameCount}/-${relearnState.confirmedDiffCount}"
                        } else "Offline • FP32"
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = Color(0xFF0B172A),
                            border = BorderStroke(1.dp, BorderDark)
                        ) {
                            Text(
                                calibTxt,
                                fontSize = 10.sp,
                                color = AccentBlue,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                            )
                        }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        StepDot("1.Photo", currentStep >= 1, currentStep == 1)
                        StepDot("2.Faces", currentStep >= 2, currentStep == 2)
                        StepDot("3.Audit", currentStep >= 3, currentStep == 3)
                    }
                }
            }

            // Compact Live Libs & Telemetry Pill Bar (tap to inspect hidden details)
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable { onToggleLibs() }
            ) {
                item {
                    LivePill(
                        label = if (showLibsInspector) "Hide Live Libs ▲" else "Live Libs & Logs ▼",
                        dotColor = dotColor,
                        highlight = showLibsInspector
                    )
                }
                item { LivePill("OpenCV ${telemetry.openCvVersion}", GreenOk) }
                item { LivePill("ORT ${telemetry.onnxRuntimeVersion}", GreenOk) }
                item { LivePill("$availModels/$totalModels FP32 Models", if (availModels == totalModels) GreenOk else AmberWarn) }
                item {
                    val ramTxt = if (telemetry.deviceRamTotalMb > 0) {
                        "RAM ${telemetry.appHeapUsedMb}/${telemetry.appHeapMaxMb}MB • Free ${telemetry.deviceRamAvailMb}MB"
                    } else "RAM ${telemetry.appHeapUsedMb}MB"
                    LivePill(ramTxt, AccentBlue)
                }
                if (telemetry.activeModelName.isNotBlank()) {
                    item { LivePill("Active: ${telemetry.activeModelName}", AccentBlue, highlight = true) }
                }
            }
        }
    }
}

@Composable
private fun StepDot(label: String, done: Boolean, active: Boolean) {
    val bg = when {
        active -> AccentBlue.copy(alpha = 0.22f)
        done -> GreenOk.copy(alpha = 0.16f)
        else -> Color(0xFF090F1D)
    }
    val txt = when {
        active -> AccentBlue
        done -> GreenOk
        else -> TextMuted
    }
    Surface(shape = RoundedCornerShape(4.dp), color = bg) {
        Text(
            label,
            fontSize = 8.5.sp,
            fontWeight = FontWeight.SemiBold,
            color = txt,
            modifier = Modifier.padding(horizontal = 5.dp, vertical = 1.dp)
        )
    }
}

@Composable
private fun LivePill(label: String, dotColor: Color, highlight: Boolean = false) {
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = if (highlight) Color(0x2638BDF8) else Color(0xFF090F1D),
        border = BorderStroke(1.dp, if (highlight) AccentBlue else BorderDark)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Box(modifier = Modifier.size(6.dp).clip(CircleShape).background(dotColor))
            Text(label, fontSize = 10.sp, color = if (highlight) TextMain else TextMuted, maxLines = 1)
        }
    }
}

@Composable
private fun LiveLibsInspectorPanel(
    telemetry: LiveRuntimeTelemetry,
    onToggleNnapi: (Boolean) -> Unit,
    onToggleGfpgan: (Boolean) -> Unit,
    onReclaimRam: () -> Unit,
    onRefresh: () -> Unit,
    onClose: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardElevated),
        border = BorderStroke(1.dp, AccentBlue.copy(alpha = 0.5f)),
        shape = RoundedCornerShape(12.dp),
        modifier = Modifier.fillMaxWidth().heightIn(max = 310.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Live Libraries, Models & Runtime Telemetry", fontWeight = FontWeight.Bold, fontSize = 13.sp, color = AccentBlue)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    TextButton(onClick = onReclaimRam, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)) {
                        Text("Free RAM", fontSize = 11.sp, color = GreenOk)
                    }
                    TextButton(onClick = onRefresh, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)) {
                        Text("Refresh", fontSize = 11.sp)
                    }
                    TextButton(onClick = onClose, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)) {
                        Text("Close", fontSize = 11.sp, color = TextMuted)
                    }
                }
            }

            // Runtime Toggles
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                    Switch(checked = telemetry.nnapiEnabled, onCheckedChange = onToggleNnapi)
                    Spacer(Modifier.width(6.dp))
                    Text("NNAPI Accel", fontSize = 11.sp, color = TextMain)
                }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                    Switch(checked = telemetry.gfpganViewerEnabled, onCheckedChange = onToggleGfpgan)
                    Spacer(Modifier.width(6.dp))
                    Text("GFPGAN 512px", fontSize = 11.sp, color = TextMain)
                }
            }

            // Memory Bar
            val heapRatio = (telemetry.appHeapUsedMb.toFloat() / telemetry.appHeapMaxMb.coerceAtLeast(1)).coerceIn(0f, 1f)
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(
                    "App Heap: ${telemetry.appHeapUsedMb}/${telemetry.appHeapMaxMb} MB • System Free: ${telemetry.deviceRamAvailMb}/${telemetry.deviceRamTotalMb} MB • Provider: ${telemetry.executionProvider} • ABI: ${telemetry.abi}",
                    fontSize = 10.sp,
                    color = TextMuted,
                    fontFamily = FontFamily.Monospace
                )
                LinearProgressIndicator(
                    progress = { heapRatio },
                    modifier = Modifier.fillMaxWidth().height(5.dp).clip(RoundedCornerShape(999.dp)),
                    color = if (heapRatio > 0.8f) RedErr else AccentBlue,
                    trackColor = BorderDark
                )
            }

            // Models Status List
            Text("On-Device FP32 ONNX Models (Sequential Load/Close)", fontSize = 11.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                telemetry.models.forEach { m ->
                    val stColor = when (m.status) {
                        ModelRunStatus.RUNNING -> AccentBlue
                        ModelRunStatus.LOADING -> AmberWarn
                        ModelRunStatus.READY -> GreenOk
                        ModelRunStatus.ERROR, ModelRunStatus.MISSING -> RedErr
                        ModelRunStatus.IDLE -> TextMuted
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(6.dp))
                            .background(Color(0xFF0A101F))
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("${m.displayName} (${m.sizeMb} MB)", fontSize = 11.sp, color = TextMain, fontWeight = FontWeight.Medium)
                            Text(m.purpose, fontSize = 9.sp, color = TextMuted)
                        }
                        Text(
                            buildString {
                                append(m.status.name)
                                if (m.lastLatencyMs > 0) append(" • ${m.lastLatencyMs}ms")
                                if (m.runCount > 0) append(" (×${m.runCount})")
                            },
                            fontSize = 10.sp,
                            fontFamily = FontFamily.Monospace,
                            color = stColor
                        )
                    }
                }
            }

            if (telemetry.lastPipelineSteps.isNotEmpty()) {
                Text("Last Pipeline Steps", fontSize = 11.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
                Text(
                    telemetry.lastPipelineSteps.joinToString(" → "),
                    fontSize = 9.sp,
                    color = AccentBlue,
                    fontFamily = FontFamily.Monospace
                )
            }

            // Live Log Console
            Text("Live Engine Logs", fontSize = 11.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFF020617))
                    .border(1.dp, BorderDark, RoundedCornerShape(6.dp))
                    .padding(8.dp)
            ) {
                Text(
                    telemetry.logs.takeLast(12).joinToString("\n").ifBlank { "No logs yet." },
                    fontSize = 9.sp,
                    lineHeight = 13.sp,
                    color = Color(0xFFCBD5E1),
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
private fun ProcessingBanner(
    stage: String,
    activeModel: String,
    latestLog: String,
    onCancel: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF0D2137)),
        border = BorderStroke(1.dp, AccentBlue),
        shape = RoundedCornerShape(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.5.dp, color = AccentBlue)
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    if (activeModel.isNotBlank()) "Stage: $stage • Running $activeModel" else "Stage: $stage",
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    color = AccentBlue
                )
                Text(latestLog, fontSize = 10.sp, color = TextMuted, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            OutlinedButton(onClick = onCancel, border = BorderStroke(1.dp, RedErr), contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)) {
                Text("Cancel", color = RedErr, fontSize = 11.sp)
            }
        }
    }
}

@Composable
private fun InputControlsCard(
    vm: KycViewModel,
    onPickSingle: () -> Unit,
    onCamSingle: () -> Unit,
    onPickRef: () -> Unit,
    onCamRef: () -> Unit,
    onPickProbe: () -> Unit,
    onCamProbe: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            // Mode Switch
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                item {
                    FilterChip(
                        selected = vm.inputMode == AuditInputMode.SINGLE_COMBINED,
                        onClick = { vm.inputMode = AuditInputMode.SINGLE_COMBINED },
                        label = { Text("Single Combined Photo", fontSize = 11.sp) }
                    )
                }
                item {
                    FilterChip(
                        selected = vm.inputMode == AuditInputMode.DUAL_SEPARATE,
                        onClick = { vm.inputMode = AuditInputMode.DUAL_SEPARATE },
                        label = { Text("Two Photos (ID + Selfie)", fontSize = 11.sp) }
                    )
                }
            }

            if (vm.inputMode == AuditInputMode.SINGLE_COMBINED) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    Button(onClick = onPickSingle, modifier = Modifier.weight(1f)) {
                        Text(if (vm.singleUri == null) "Pick Photo (HEIC/PNG/JPG)" else "Change Photo", fontSize = 12.sp, maxLines = 1)
                    }
                    OutlinedButton(onClick = onCamSingle) { Text("Camera", fontSize = 12.sp) }
                }
                vm.singlePreviewBmp?.let { bmp ->
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = "Combined Preview",
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(110.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color(0xFF060A13)),
                        contentScale = ContentScale.Fit
                    )
                }

                // Order Mode selector (desktop parity)
                Text("Comparison Mode", fontSize = 11.sp, color = TextMuted)
                LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(OrderMode.entries) { om ->
                        FilterChip(
                            selected = vm.orderMode == om,
                            onClick = { vm.orderMode = om },
                            label = { Text(om.label, fontSize = 10.sp) }
                        )
                    }
                }
            } else {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            Button(onClick = onPickRef, modifier = Modifier.weight(1f), contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp)) {
                                Text(if (vm.refUri == null) "1. Ref ID" else "Ref ✓", fontSize = 11.sp)
                            }
                            OutlinedButton(onClick = onCamRef, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp)) {
                                Text("Cam", fontSize = 11.sp)
                            }
                        }
                        vm.refPreviewBmp?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Ref Preview",
                                modifier = Modifier.fillMaxWidth().height(90.dp).clip(RoundedCornerShape(8.dp)).background(Color(0xFF060A13)),
                                contentScale = ContentScale.Fit
                            )
                        }
                    }
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            Button(onClick = onPickProbe, modifier = Modifier.weight(1f), contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp)) {
                                Text(if (vm.probeUri == null) "2. Selfie" else "Selfie ✓", fontSize = 11.sp)
                            }
                            OutlinedButton(onClick = onCamProbe, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp)) {
                                Text("Cam", fontSize = 11.sp)
                            }
                        }
                        vm.probePreviewBmp?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Probe Preview",
                                modifier = Modifier.fillMaxWidth().height(90.dp).clip(RoundedCornerShape(8.dp)).background(Color(0xFF060A13)),
                                contentScale = ContentScale.Fit
                            )
                        }
                    }
                }
                if (vm.refUri != null && vm.probeUri != null) {
                    OutlinedButton(onClick = { vm.swapDualMasterImages() }, modifier = Modifier.fillMaxWidth()) {
                        Text("Swap Master (Ref ↔ Probe)", fontSize = 11.sp)
                    }
                }
            }

            // Resolution Selector
            Text("Crop & Enhancement Resolution", fontSize = 11.sp, color = TextMuted)
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                items(ResolutionOption.entries) { opt ->
                    FilterChip(
                        selected = vm.resolutionOption == opt,
                        onClick = { vm.resolutionOption = opt },
                        label = { Text(opt.label, fontSize = 10.sp) }
                    )
                }
            }

            Button(
                onClick = { vm.identifyFaces() },
                enabled = !vm.isBusy && vm.openCvReady,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Step 1: Identify Faces", fontWeight = FontWeight.SemiBold)
            }

            vm.errorText?.let { err ->
                Text(err, color = RedErr, fontSize = 11.sp)
            }
        }
    }
}

@Composable
private fun FacePickerCard(vm: KycViewModel) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Step 2: Select Master & Faces (${vm.pickerFaces.size})", fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = TextMain)
                    Text(
                        if (vm.inputMode == AuditInputMode.DUAL_SEPARATE) {
                            "Tap a REF face & a PROBE face to compare."
                        } else {
                            "Tap a face to set/change Master at any time."
                        },
                        fontSize = 10.sp,
                        color = TextMuted
                    )
                }
                Button(onClick = { vm.runComparison() }, enabled = !vm.isBusy) {
                    Text("Compare →", fontSize = 12.sp)
                }
            }

            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(vm.pickerFaces) { item ->
                    val isMaster = if (vm.inputMode == AuditInputMode.DUAL_SEPARATE) {
                        item.faceId == vm.selectedRefFaceId
                    } else {
                        item.faceId == vm.masterFaceId
                    }
                    val isSelected = if (vm.inputMode == AuditInputMode.DUAL_SEPARATE) {
                        item.faceId == vm.selectedRefFaceId || item.faceId == vm.selectedProbeFaceId
                    } else {
                        vm.selectedFaceIds.contains(item.faceId) || isMaster
                    }
                    Column(
                        modifier = Modifier
                            .width(118.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color(0xFF0A101F))
                            .border(
                                width = if (isMaster) 2.dp else 1.dp,
                                color = if (isMaster) GreenOk else if (isSelected) AccentBlue else BorderDark,
                                shape = RoundedCornerShape(10.dp)
                            )
                            .clickable { vm.selectMasterFace(item.faceId) }
                            .padding(6.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Image(
                            bitmap = item.thumbnail.asImageBitmap(),
                            contentDescription = item.faceId,
                            modifier = Modifier.size(88.dp).clip(RoundedCornerShape(8.dp)),
                            contentScale = ContentScale.Crop
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            if (isMaster) "${item.faceId} ★" else item.faceId,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (isMaster) GreenOk else TextMain
                        )
                        Text("${item.boxPixels} • ${item.detection.estimatedAge}y", fontSize = 9.sp, color = TextMuted)
                        if (!isMaster && vm.inputMode == AuditInputMode.SINGLE_COMBINED) {
                            TextButton(
                                onClick = { vm.toggleFaceSelection(item.faceId) },
                                contentPadding = PaddingValues(0.dp),
                                modifier = Modifier.height(24.dp)
                            ) {
                                Text(if (isSelected) "Included ✓" else "Include", fontSize = 10.sp)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun VerdictBannerCard(
    res: AuditResult,
    activePair: PairComparisonResult?,
    vm: KycViewModel,
    onJumpZone: (String) -> Unit
) {
    val badgeColor = when (res.decision) {
        "APPROVED" -> GreenOk
        "MANUAL_REVIEW" -> AmberWarn
        else -> RedErr
    }
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.5.dp, badgeColor),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(color = badgeColor.copy(alpha = 0.2f), shape = RoundedCornerShape(6.dp)) {
                    Text(
                        res.decision,
                        color = badgeColor,
                        fontWeight = FontWeight.ExtraBold,
                        fontSize = 14.sp,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
                Text(res.reasons.joinToString(" • "), fontSize = 10.sp, color = TextMuted, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            Text(res.headline, fontWeight = FontWeight.Bold, fontSize = 16.sp, color = TextMain)
            Text(res.explanation, fontSize = 11.sp, color = TextMuted)

            // 4 KPI Cards
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                KpiBox("Fused Score", "${res.unifiedScore}", Modifier.weight(1f))
                KpiBox("Match %", "${res.matchPct}%", Modifier.weight(1f))
                KpiBox("Faces/Pairs", "${res.totalFacesDetected}/${res.totalPairsEvaluated}", Modifier.weight(1f))
                KpiBox("Rot / Time", "${res.appliedRotationDeg}° / ${res.processingMs}ms", Modifier.weight(1f))
            }

            // Bullet Takeaways
            if (res.bulletTakeaways.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    res.bulletTakeaways.forEach { b ->
                        Text("• $b", fontSize = 10.sp, color = Color(0xFFCBD5E1))
                    }
                }
            }

            // Discrepancy Pointers (tap to jump straight into Zoom Comparator)
            val ptrs = activePair?.discrepancyPointers ?: emptyList()
            if (ptrs.isNotEmpty()) {
                Text("What to Look For (Tap to Zoom)", fontSize = 11.sp, fontWeight = FontWeight.SemiBold, color = AmberWarn)
                LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(ptrs) { p ->
                        AssistChip(
                            onClick = { onJumpZone(p.zoneKey) },
                            label = { Text("${p.feature} (${p.agreementPct}%)", fontSize = 10.sp, color = AmberWarn) }
                        )
                    }
                }
            }

            // Recheck & Reinforce Re-learning Bar
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                item {
                    OutlinedButton(onClick = { vm.identifyFaces() }, enabled = !vm.isBusy, contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)) {
                        Text("Recheck Photo", fontSize = 10.sp)
                    }
                }
                item {
                    OutlinedButton(onClick = { vm.runComparison() }, enabled = !vm.isBusy, contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)) {
                        Text("Re-compare", fontSize = 10.sp)
                    }
                }
                item {
                    OutlinedButton(
                        onClick = { vm.reinforceAndRecheck("SAME_PERSON") },
                        enabled = !vm.isBusy,
                        border = BorderStroke(1.dp, GreenOk),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                    ) {
                        Text("Reinforce: Same (+)", color = GreenOk, fontSize = 10.sp)
                    }
                }
                item {
                    OutlinedButton(
                        onClick = { vm.reinforceAndRecheck("DIFFERENT_PERSON") },
                        enabled = !vm.isBusy,
                        border = BorderStroke(1.dp, RedErr),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                    ) {
                        Text("Reinforce: Diff (-)", color = RedErr, fontSize = 10.sp)
                    }
                }
                item {
                    TextButton(onClick = { vm.reinforceAndRecheck("RESET") }, enabled = !vm.isBusy) {
                        Text("Reset Learning", fontSize = 10.sp, color = TextMuted)
                    }
                }
            }
        }
    }
}

@Composable
private fun KpiBox(label: String, value: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0xFF0A101F))
            .border(1.dp, BorderDark, RoundedCornerShape(8.dp))
            .padding(horizontal = 6.dp, vertical = 6.dp)
    ) {
        Text(label, fontSize = 9.sp, color = TextMuted, maxLines = 1)
        Text(value, fontSize = 12.sp, fontWeight = FontWeight.Bold, color = TextMain, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun PairTabsRow(
    pairs: List<PairComparisonResult>,
    activeIndex: Int,
    onSelect: (Int) -> Unit
) {
    LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        items(pairs.indices.toList()) { idx ->
            val p = pairs[idx]
            val selected = idx == activeIndex
            FilterChip(
                selected = selected,
                onClick = { onSelect(idx) },
                label = { Text("${p.faceAId} ↔ ${p.faceBId} (${p.matchPct}%)", fontSize = 11.sp) }
            )
        }
    }
}

@Composable
private fun ForensicBreakdownCard(
    pair: PairComparisonResult,
    profA: FaceProfileData,
    profB: FaceProfileData,
    selectedZoneKey: String,
    onSelectZone: (String) -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("29-Check Forensic Breakdown (Variance First)", fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = TextMain)
                Text("${pair.matchedZones}/${pair.totalZones} Matched", fontSize = 11.sp, color = AccentBlue)
            }

            pair.zonesVarianceFirst.forEach { z ->
                val isVar = z.status != "MATCH"
                val isSelected = z.zoneKey == selectedZoneKey
                val bmpA = pickZoneBitmap(profA, z.zoneKey, false)
                val bmpB = pickZoneBitmap(profB, z.zoneKey, false)

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isVar) Color(0x1FF59E0B) else Color(0x1222C55E))
                        .border(
                            width = if (isSelected) 1.5.dp else 0.5.dp,
                            color = if (isSelected) AccentBlue else BorderDark,
                            shape = RoundedCornerShape(8.dp)
                        )
                        .clickable { onSelectZone(z.zoneKey) }
                        .padding(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    // Inline side-by-side zone thumbnails (desktop parity)
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        Image(
                            bitmap = bmpA.asImageBitmap(),
                            contentDescription = profA.faceId,
                            modifier = Modifier.size(42.dp).clip(RoundedCornerShape(6.dp)).background(Color(0xFF1A1E22)),
                            contentScale = ContentScale.Crop
                        )
                        Image(
                            bitmap = bmpB.asImageBitmap(),
                            contentDescription = profB.faceId,
                            modifier = Modifier.size(42.dp).clip(RoundedCornerShape(6.dp)).background(Color(0xFF1A1E22)),
                            contentScale = ContentScale.Crop
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(z.plainName, fontWeight = FontWeight.SemiBold, color = TextMain, fontSize = 12.sp)
                        Text(z.observation, color = Color(0xFFCBD5E1), fontSize = 10.sp)
                        Text("Audit: ${z.detail}", color = TextMuted, fontSize = 9.sp, fontFamily = FontFamily.Monospace)
                    }
                    Column(horizontalAlignment = Alignment.End) {
                        Text(
                            "${z.status}\n${z.agreementPct}%",
                            color = if (isVar) AmberWarn else GreenOk,
                            fontWeight = FontWeight.Bold,
                            fontSize = 10.sp,
                            lineHeight = 13.sp
                        )
                    }
                }
            }
        }
    }
}

private fun pickZoneBitmap(p: FaceProfileData, zoneKey: String, showRaw: Boolean): Bitmap {
    if (showRaw || zoneKey == "raw_full") return p.rawCrop
    if (zoneKey == "enhanced_full") return p.viewerEnhanced512
    return p.zoneZooms[zoneKey] ?: p.viewerEnhanced512
}

@Composable
fun SideBySideZoomCard(
    profA: FaceProfileData,
    profB: FaceProfileData,
    selectedZoneKey: String,
    onZoneSelect: (String) -> Unit,
    viewportHeightDp: Int = 340
) {
    var zoomScale by remember(profA.faceId, profB.faceId) { mutableFloatStateOf(1f) }
    var panX by remember(profA.faceId, profB.faceId) { mutableFloatStateOf(0f) }
    var panY by remember(profA.faceId, profB.faceId) { mutableFloatStateOf(0f) }
    var showRaw by remember(profA.faceId, profB.faceId) { mutableStateOf(false) }

    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Side-by-Side Zoom Comparator (512px)", fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = TextMain)
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    FilterChip(selected = !showRaw, onClick = { showRaw = false }, label = { Text("Enhanced", fontSize = 10.sp) })
                    FilterChip(selected = showRaw, onClick = { showRaw = true }, label = { Text("Raw", fontSize = 10.sp) })
                    TextButton(onClick = { zoomScale = 1f; panX = 0f; panY = 0f }, contentPadding = PaddingValues(horizontal = 6.dp)) {
                        Text("Reset", fontSize = 10.sp)
                    }
                }
            }

            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                val zones = listOf(
                    "enhanced_full" to "Full 512px",
                    "landmark_mesh" to "106-pt Mesh",
                    "eyes" to "Eyes",
                    "nose" to "Nose",
                    "philtrum" to "Philtrum",
                    "lips" to "Lips",
                    "ears_pair" to "Ears L+R",
                    "left_ear" to "Left Ear",
                    "right_ear" to "Right Ear",
                    "left_cheek" to "L Cheek",
                    "right_cheek" to "R Cheek",
                    "forehead" to "Forehead",
                    "jaw_chin" to "Jaw/Chin"
                )
                items(zones) { (k, label) ->
                    FilterChip(
                        selected = selectedZoneKey == k && !showRaw,
                        onClick = { showRaw = false; onZoneSelect(k); panX = 0f; panY = 0f },
                        label = { Text(label, fontSize = 10.sp) }
                    )
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${String.format("%.1f", zoomScale)}×", fontSize = 11.sp, color = AccentBlue, fontFamily = FontFamily.Monospace)
                Slider(
                    value = zoomScale,
                    onValueChange = { zoomScale = it },
                    valueRange = 1f..5f,
                    modifier = Modifier.weight(1f)
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(viewportHeightDp.dp)
                    .pointerInput(profA.faceId, profB.faceId) {
                        detectTransformGestures { _, pan, zoom, _ ->
                            val nextScale = (zoomScale * zoom).coerceIn(1f, 5f)
                            zoomScale = nextScale
                            val maxPanX = (size.width * 0.25f) * (nextScale - 1f)
                            val maxPanY = (size.height * 0.5f) * (nextScale - 1f)
                            panX = (panX + pan.x).coerceIn(-maxPanX, maxPanX)
                            panY = (panY + pan.y).coerceIn(-maxPanY, maxPanY)
                        }
                    },
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                listOf(profA, profB).forEach { prof ->
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color(0xFF1A1E22))
                            .border(1.dp, BorderDark, RoundedCornerShape(10.dp)),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text(
                            "${prof.faceId} • ${prof.detection.estimatedAge}y • ${if (prof.isLive) "Live" else "Screen/ID"}",
                            fontSize = 10.sp,
                            color = AccentBlue,
                            maxLines = 1,
                            modifier = Modifier.padding(4.dp)
                        )
                        Box(
                            modifier = Modifier.fillMaxSize().clip(RoundedCornerShape(8.dp)),
                            contentAlignment = Alignment.Center
                        ) {
                            Image(
                                bitmap = pickZoneBitmap(prof, selectedZoneKey, showRaw).asImageBitmap(),
                                contentDescription = prof.faceId,
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer(
                                        scaleX = zoomScale,
                                        scaleY = zoomScale,
                                        translationX = panX,
                                        translationY = panY
                                    ),
                                contentScale = ContentScale.Fit
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun AnnotatedMapPreviewCard(bitmap: Bitmap, title: String, modifier: Modifier = Modifier) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = AccentBlue)
            Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = title,
                modifier = Modifier.fillMaxSize().clip(RoundedCornerShape(8.dp)).background(Color(0xFF060A13)),
                contentScale = ContentScale.Fit
            )
        }
    }
}

@Composable
private fun EmptyComparatorPlaceholder(modifier: Modifier = Modifier) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(14.dp),
        modifier = modifier
    ) {
        Box(modifier = Modifier.fillMaxSize().padding(28.dp), contentAlignment = Alignment.Center) {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .border(1.5.dp, AccentBlue.copy(alpha = 0.5f), RoundedCornerShape(18.dp))
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_launcher_background),
                        contentDescription = null,
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Crop
                    )
                    Image(
                        painter = painterResource(id = R.drawable.ic_launcher_foreground),
                        contentDescription = "VeriSight KYC",
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit
                    )
                }
                Text("VeriSight KYC", fontSize = 20.sp, fontWeight = FontWeight.ExtraBold, color = TextMain)
                Text("Offline Forensic Identity Lab • 100% On-Device", fontSize = 12.sp, color = AccentBlue)
                Text(
                    "Pick a photo or share directly from Gallery to inspect dossier-cut faces, 106-pt landmark mesh, 512px Zoom Comparator, and variance-first 29-check FISWG breakdown.",
                    fontSize = 12.sp,
                    color = TextMuted
                )
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    LivePill("FP32 Dual-Engine", GreenOk)
                    LivePill("Zero-DCE + ESRGAN", AccentBlue)
                    LivePill("HEIC/PNG/JPG", GreenOk)
                }
            }
        }
    }
}

@Composable
private fun RawJsonAuditCard(rawJson: String, expanded: Boolean, onToggle: () -> Unit) {
    val clipboard = LocalClipboardManager.current
    var copied by remember(rawJson) { mutableStateOf(false) }

    Card(
        colors = CardDefaults.cardColors(containerColor = CardDark),
        border = BorderStroke(1.dp, BorderDark),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth().clickable { onToggle() },
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Raw JSON Forensic Audit Record", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = TextMuted)
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        if (copied) "Copied ✓" else "Copy JSON",
                        fontSize = 11.sp,
                        color = if (copied) GreenOk else TextMuted,
                        modifier = Modifier.clickable {
                            clipboard.setText(AnnotatedString(rawJson))
                            copied = true
                        }
                    )
                    Text(if (expanded) "Hide ▲" else "Show ▼", fontSize = 11.sp, color = AccentBlue)
                }
            }
            AnimatedVisibility(visible = expanded) {
                Text(
                    rawJson,
                    fontSize = 10.sp,
                    lineHeight = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color(0xFFCBD5E1),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(Color(0xFF020617))
                        .padding(8.dp)
                )
            }
        }
    }
}
