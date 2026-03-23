package com.example.emotiondetection.ui
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
class FaceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {
    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }
    private val cornerPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 10f
        isAntiAlias = true
    }
    private var faceRect: RectF? = null
    private var imageWidth: Int = 1
    private var imageHeight: Int = 1
    private val cornerLength = 40f
    fun setImageDimensions(width: Int, height: Int) {
        if (width > 0 && height > 0) {
            imageWidth = width
            imageHeight = height
        }
    }
    fun setFaceRect(rect: org.opencv.core.Rect?) {
        if (rect != null) {
            faceRect = RectF(
                rect.x.toFloat(),
                rect.y.toFloat(),
                (rect.x + rect.width).toFloat(),
                (rect.y + rect.height).toFloat()
            )
        } else {
            faceRect = null
        }
        postInvalidate()
    }
    fun clearFaceRect() {
        faceRect = null
        postInvalidate()
    }
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val rect = faceRect ?: return
        val scaleX = width.toFloat() / imageWidth
        val scaleY = height.toFloat() / imageHeight
        val scaledRect = RectF(
            width - (rect.right * scaleX),  
            rect.top * scaleY,
            width - (rect.left * scaleX),   
            rect.bottom * scaleY
        )
        canvas.drawRect(scaledRect, boxPaint)
        drawCornerAccents(canvas, scaledRect)
    }
    private fun drawCornerAccents(canvas: Canvas, rect: RectF) {
        val len = cornerLength
        canvas.drawLine(rect.left, rect.top, rect.left + len, rect.top, cornerPaint)
        canvas.drawLine(rect.left, rect.top, rect.left, rect.top + len, cornerPaint)
        canvas.drawLine(rect.right, rect.top, rect.right - len, rect.top, cornerPaint)
        canvas.drawLine(rect.right, rect.top, rect.right, rect.top + len, cornerPaint)
        canvas.drawLine(rect.left, rect.bottom, rect.left + len, rect.bottom, cornerPaint)
        canvas.drawLine(rect.left, rect.bottom, rect.left, rect.bottom - len, cornerPaint)
        canvas.drawLine(rect.right, rect.bottom, rect.right - len, rect.bottom, cornerPaint)
        canvas.drawLine(rect.right, rect.bottom, rect.right, rect.bottom - len, cornerPaint)
    }
    fun setBoxColor(color: Int) {
        boxPaint.color = color
        cornerPaint.color = color
        postInvalidate()
    }
    fun setBoxStrokeWidth(width: Float) {
        boxPaint.strokeWidth = width
        postInvalidate()
    }
}
