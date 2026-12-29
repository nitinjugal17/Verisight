package com.nitinjugal.kycstack.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nitinjugal.kycstack.R
import com.nitinjugal.kycstack.ui.theme.AshokaBlue
import com.nitinjugal.kycstack.ui.theme.BharatGreen
import com.nitinjugal.kycstack.ui.theme.BharatSaffron
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

@Composable
fun VeriSightLogo(
    size: Dp = 40.dp,
    cornerRadius: Dp = 10.dp,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .size(size)
            .clip(RoundedCornerShape(cornerRadius))
            .border(1.dp, Color(0xFF38BDF8).copy(alpha = 0.45f), RoundedCornerShape(cornerRadius)),
    ) {
        Image(
            painter = painterResource(id = R.drawable.ic_launcher_background),
            contentDescription = null,
            modifier = Modifier.fillMaxSize(),
            contentScale = ContentScale.Crop,
        )
        Image(
            painter = painterResource(id = R.drawable.ic_launcher_foreground),
            contentDescription = stringResource(R.string.logo_cd),
            modifier = Modifier.fillMaxSize(),
            contentScale = ContentScale.Fit,
        )
    }
}

@Composable
fun BharatFlagBadge(
    width: Dp = 24.dp,
    height: Dp = 16.dp,
    modifier: Modifier = Modifier,
) {
    val description = stringResource(R.string.flag_bharat_cd)
    Box(
        modifier = modifier
            .width(width)
            .height(height)
            .clip(RoundedCornerShape(3.dp))
            .border(0.6.dp, Color.White.copy(alpha = 0.25f), RoundedCornerShape(3.dp))
            .semantics { contentDescription = description },
    ) {
        Canvas(modifier = Modifier.matchParentSize()) {
            val stripeHeight = size.height / 3f
            drawRect(
                color = BharatSaffron,
                topLeft = Offset.Zero,
                size = Size(size.width, stripeHeight),
            )
            drawRect(
                color = Color.White,
                topLeft = Offset(0f, stripeHeight),
                size = Size(size.width, stripeHeight),
            )
            drawRect(
                color = BharatGreen,
                topLeft = Offset(0f, stripeHeight * 2f),
                size = Size(size.width, stripeHeight),
            )
            val center = Offset(size.width / 2f, size.height / 2f)
            val radius = stripeHeight * 0.39f
            drawCircle(
                color = AshokaBlue,
                radius = radius,
                center = center,
                style = Stroke(width = (radius * 0.16f).coerceAtLeast(1f)),
            )
            drawCircle(
                color = AshokaBlue,
                radius = (radius * 0.18f).coerceAtLeast(1f),
                center = center,
            )
            for (i in 0 until 24) {
                val angle = (i * 15.0) * (PI / 180.0)
                val endX = center.x + (cos(angle) * radius).toFloat()
                val endY = center.y + (sin(angle) * radius).toFloat()
                drawLine(
                    color = AshokaBlue,
                    start = center,
                    end = Offset(endX, endY),
                    strokeWidth = (radius * 0.08f).coerceAtLeast(0.6f),
                )
            }
        }
    }
}

@Composable
fun MadeInBharatFooter(
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = Color(0xFF0B1426),
        modifier = modifier.border(0.9.dp, Color(0xFF1E293B), RoundedCornerShape(999.dp)),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = stringResource(R.string.made_with),
                style = MaterialTheme.typography.labelMedium,
                fontSize = 11.5.sp,
                color = Color(0xFFCBD5E1),
            )
            Icon(
                imageVector = Icons.Filled.Favorite,
                contentDescription = "love",
                tint = Color(0xFFEF4444),
                modifier = Modifier.size(14.dp),
            )
            VeriSightLogo(size = 18.dp, cornerRadius = 5.dp)
            Text(
                text = stringResource(R.string.in_bharat),
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                fontSize = 11.5.sp,
                color = Color(0xFFF1F5F9),
            )
            BharatFlagBadge(width = 23.dp, height = 15.dp)
        }
    }
}
