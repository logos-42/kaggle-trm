# Twitter API 访问问题说明

## 当前问题

你的Twitter API凭证返回了 **403 Forbidden** 错误，错误信息显示：

```
You currently have access to a subset of X API V2 endpoints and limited v1.1 endpoints 
(e.g. media post, oauth) only. If you need access to this endpoint, you may need a 
different access level.
```

## 问题原因

Twitter API的 `get_status` (获取推文) 端点需要**更高的访问级别**。免费/基础级别的API无法访问这个端点。

## 解决方案

### 方案1: 升级Twitter API访问级别（推荐）

1. 访问 [Twitter Developer Portal](https://developer.twitter.com/en/portal/products)
2. 查看当前的API访问级别
3. 申请升级到 **Basic** 或 **Pro** 级别
4. 注意：某些级别可能需要付费

### 方案2: 使用Twitter API v2

Twitter API v2有不同的端点和认证方式。需要：
- 使用Bearer Token认证
- 使用v2的端点（如 `tweets` 端点）

### 方案3: 使用第三方数据源

如果MFTC数据集已经有人通过API获取了推文文本，可以：
- 查找是否有包含推文文本的完整数据集
- 联系MFTC数据集的作者
- 查找学术数据共享平台

### 方案4: 使用其他数据源

考虑使用其他包含推文文本的道德情感数据集，例如：
- Davidson数据集（我们已经下载了CSV格式，包含推文文本）

## 当前状态

✅ **已完成：**
- API凭证已配置
- 下载脚本已创建
- Davidson数据集已下载（`data/labeled_data.csv`）

❌ **待解决：**
- Twitter API访问级别不足
- 需要MFTC数据集的输入JSON文件（包含推文ID）

## 下一步建议

1. **检查API访问级别**：登录Twitter开发者平台，查看当前访问级别
2. **申请升级**：如果需要，申请更高的API访问级别
3. **获取MFTC输入文件**：找到包含推文ID的MFTC数据集JSON文件
4. **备用方案**：如果无法升级API，考虑使用Davidson数据集或其他数据源

## 相关链接

- [Twitter API产品页面](https://developer.x.com/en/portal/products)
- [Twitter API v2文档](https://developer.twitter.com/en/docs/twitter-api)
- [MFTC数据集信息](https://par.nsf.gov/biblio/10138557)

