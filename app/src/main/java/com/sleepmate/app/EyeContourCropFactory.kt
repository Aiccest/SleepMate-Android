package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.*

/** One pose-compensated ML Kit contour-derived crop per eye for the OpenVINO pipeline. */
internal object EyeContourCropFactory {
    fun create(
        source: Bitmap,
        contour: List<FaceKeypoint>,
        eulerXDegrees: Float,
        eulerYDegrees: Float,
        eulerZDegrees: Float
    ): Pair<Bitmap, Rect>? {
        if (source.isRecycled || contour.size < 6 || contour.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        val cx = contour.map { it.x }.average().toFloat()
        val cy = contour.map { it.y }.average().toFloat()
        var xx=0.0; var yy=0.0; var xy=0.0
        contour.forEach { val dx=(it.x-cx).toDouble(); val dy=(it.y-cy).toDouble(); xx+=dx*dx; yy+=dy*dy; xy+=dx*dy }
        val contourAngle=(0.5*atan2(2.0*xy,xx-yy)).toFloat()
        val contourDegrees=Math.toDegrees(contourAngle.toDouble()).toFloat()
        fun angleDelta(a:Float,b:Float):Float { val d=(a-b+540f)%360f-180f; return abs(d) }
        val poseRoll=-eulerZDegrees
        val angle=if(poseRoll.isFinite() && angleDelta(contourDegrees,poseRoll)<=30f) Math.toRadians(poseRoll.toDouble()).toFloat() else contourAngle
        val ux=cos(angle); val uy=sin(angle); val vx=-uy; val vy=ux
        val projected=contour.map { val dx=it.x-cx; val dy=it.y-cy; (dx*ux+dy*uy) to (dx*vx+dy*vy) }
        val minU=projected.minOf{it.first}; val maxU=projected.maxOf{it.first}
        val minV=projected.minOf{it.second}; val maxV=projected.maxOf{it.second}
        val yaw=abs(eulerYDegrees).coerceIn(0f,65f); val pitch=abs(eulerXDegrees).coerceIn(0f,65f)
        val yawExpansion=(1f/cos(Math.toRadians(yaw.toDouble()).toFloat())).coerceIn(1f,2.37f)
        val pitchExpansion=(1f/cos(Math.toRadians(pitch.toDouble()).toFloat())).coerceIn(1f,2.37f)
        val cropWidth=(maxU-minU).coerceAtLeast(1f)*1.35f*(1f+(yawExpansion-1f)*.65f)
        val cropHeight=(maxV-minV).coerceAtLeast(1f)*1.75f*(1f+(pitchExpansion-1f)*.65f)
        if(cropWidth<6f || cropHeight<4f || cropWidth>source.width*.45f || cropHeight>source.height*.35f) return null
        val halfW=cropWidth/2f; val halfH=cropHeight/2f
        fun point(u:Float,v:Float)=android.graphics.PointF(cx+ux*u+vx*v,cy+uy*u+vy*v)
        val corners=listOf(point(-halfW,-halfH),point(halfW,-halfH),point(halfW,halfH),point(-halfW,halfH))
        if(corners.any{it.x<0f || it.y<0f || it.x>source.width || it.y>source.height}) return null
        val region=OrientedRegion(cx,cy,cropWidth,cropHeight,Math.toDegrees(angle.toDouble()).toFloat(),corners)
        val crop=cropOrientedRegion(source,region) ?: return null
        val bounds=Rect(corners.minOf{it.x}.toInt().coerceAtLeast(0),corners.minOf{it.y}.toInt().coerceAtLeast(0),
            corners.maxOf{it.x}.toInt().coerceAtMost(source.width),corners.maxOf{it.y}.toInt().coerceAtMost(source.height))
        return crop to bounds
    }
}
