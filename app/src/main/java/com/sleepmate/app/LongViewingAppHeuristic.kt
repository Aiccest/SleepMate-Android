package com.sleepmate.app

import android.content.pm.ApplicationInfo
import java.util.Locale

/**
 * Selects likely long-viewing content apps for the first-run monitor-app defaults.
 *
 * Android does not expose a reliable API for determining whether another app is
 * currently showing a video or keeping its screen awake. This is intentionally a
 * best-effort app-purpose heuristic; users remain free to change the selection.
 */
internal object LongViewingAppHeuristic {
    private val contentKeywords = listOf(
        // Short video, video, streaming and live content (including lite/HD editions).
        "抖音", "douyin", "快手", "kuaishou", "哔哩", "bilibili",
        "视频", "短视频", "直播", "影视", "追剧", "电影",
        "腾讯视频", "爱奇艺", "iqiyi", "优酷", "youku", "芒果tv",
        "西瓜视频", "搜狐视频", "咪咕视频", "央视频",
        // Social/content platforms that also host long-form viewing.
        "微信", "wechat", "weixin", "小红书", "xiaohongshu",
        "微博", "weibo",
        // Shopping platforms with product videos and live shopping.
        "淘宝", "taobao", "天猫", "tmall", "京东", "jingdong",
        "拼多多", "pinduoduo",
        // Reading, comics, news and information.
        "微信读书", "番茄小说", "番茄免费小说", "起点", "七猫",
        "掌阅", "书旗", "晋江", "小说", "阅读", "读书", "漫画",
        "知乎", "新闻", "资讯", "novel", "reader", "comics"
    )

    private val knownPackageTokens = listOf(
        "com.ss.android.ugc.aweme",       // Douyin and Lite
        "com.kuaishou",                   // Kuaishou and Lite
        "com.smile.gifmaker",             // Kuaishou
        "com.tencent.mm",                 // WeChat
        "com.tencent.mobileqq",           // QQ
        "com.xingin.xhs",                 // Xiaohongshu
        "com.sina.weibo",                 // Weibo
        "com.taobao.taobao",              // Taobao
        "com.tmall.wireless",             // Tmall
        "com.jingdong.app.mall",          // JD
        "com.xunmeng.pinduoduo",          // Pinduoduo
        "tv.danmaku.bili",                // Bilibili
        "com.tencent.qqlive",             // Tencent Video
        "com.qiyi.video",                 // iQIYI
        "com.youku.phone"                 // Youku
    )

    fun isCandidate(applicationInfo: ApplicationInfo, label: String): Boolean {
        val packageName = applicationInfo.packageName.lowercase(Locale.ROOT)
        val appLabel = label.lowercase(Locale.ROOT)

        if (knownPackageTokens.any { token -> packageName.contains(token) }) return true
        if (contentKeywords.any { keyword -> appLabel.contains(keyword.lowercase(Locale.ROOT)) }) {
            return true
        }

        return when (applicationInfo.category) {
            ApplicationInfo.CATEGORY_VIDEO,
            ApplicationInfo.CATEGORY_SOCIAL,
            ApplicationInfo.CATEGORY_NEWS -> true
            else -> false
        }
    }
}
