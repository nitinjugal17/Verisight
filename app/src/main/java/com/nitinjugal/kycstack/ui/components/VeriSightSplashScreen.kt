package com.nitinjugal.kycstack.ui.components

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nitinjugal.kycstack.ui.theme.BharatGreen
import com.nitinjugal.kycstack.ui.theme.BharatSaffron

@Composable
fun VeriSightSplashScreen(
    progress: Float,
    stageLabel: String,
    errorMessage: String?,
    onRetry: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val animatedProgress by animateFloatAsState(
        targetValue = progress.coerceIn(0f, 1f),
        animationSpec = tween(durationMillis = 320),
        label = "verisight_startup_progress",
    )

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(
                Brush.radialGradient(
                    colors = listOf(
                        Color(0xFF102447),
                        Color(0xFF070C18),
                        Color(0xFF040812),
                    ),
                    radius = 950f,
                )
            )
            .windowInsetsPadding(WindowInsets.safeDrawing),
    ) {
        // Subtle top Bharat tricolor accent bar
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(3.dp)
                .align(Alignment.TopCenter)
                .background(
                    Brush.horizontalGradient(
                        colors = listOf(
                            BharatSaffron.copy(alpha = 0.9f),
                            Color.White.copy(alpha = 0.85f),
                            BharatGreen.copy(alpha = 0.9f),
                        )
                    )
                )
        )

        Column(
            modifier = Modifier
                .align(Alignment.Center)
                .widthIn(max = 360.dp)
                .padding(horizontal = 28.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Surface(
                shape = RoundedCornerShape(28.dp),
                color = Color(0xFF0D1F3C).copy(alpha = 0.72f),
                shadowElevation = 18.dp,
                modifier = Modifier.border(
                    1.dp,
                    Brush.linearGradient(
                        listOf(Color(0xFF38BDF8).copy(alpha = 0.5f), Color(0xFF10B981).copy(alpha = 0.45f))
                    ),
                    RoundedCornerShape(28.dp),
                ),
            ) {
                Box(modifier = Modifier.padding(14.dp)) {
                    VeriSightLogo(size = 96.dp, cornerRadius = 22.dp)
                }
            }

            Spacer(Modifier.height(22.dp))

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "VeriSight KYC",
                    style = MaterialTheme.typography.headlineMedium.copy(fontWeight = FontWeight.Bold),
                    color = Color(0xFFF1F5F9),
                )
                Surface(
                    shape = RoundedCornerShape(6.dp),
                    color = Color(0x1A22C55E),
                    modifier = Modifier.border(1.dp, Color(0xFF22C55E).copy(alpha = 0.5f), RoundedCornerShape(6.dp)),
                ) {
                    Text(
                        text = "v1.0",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = Color(0xFF22C55E),
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }
            }

            Spacer(Modifier.height(6.dp))

            Text(
                text = "Offline Forensic Biometric Verification Engine\nOpenCV • ONNX Runtime • 29-Check FISWG Parity",
                style = MaterialTheme.typography.bodySmall,
                color = Color(0xFF94A3B8),
                textAlign = TextAlign.Center,
            )

            Spacer(Modifier.height(34.dp))

            if (errorMessage != null) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = Color(0xFF2A1215),
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(1.dp, Color(0xFFEF4444).copy(alpha = 0.5f), RoundedCornerShape(14.dp)),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = errorMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFFFCA5A5),
                            textAlign = TextAlign.Center,
                        )
                        Button(
                            onClick = onRetry,
                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFEF4444)),
                            modifier = Modifier.testTag("splash_retry_button"),
                        ) {
                            Text("Retry Engine Init")
                        }
                    }
                }
            } else {
                LinearProgressIndicator(
                    progress = { animatedProgress },
                    color = Color(0xFF38BDF8),
                    trackColor = Color(0xFF1E293B),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(5.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .testTag("splash_progress_bar"),
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text = stageLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFF94A3B8),
                    textAlign = TextAlign.Center,
                )
            }
        }

        MadeInBharatFooter(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 26.dp),
        )
    }
}
