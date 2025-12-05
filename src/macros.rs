/// 使用 JSON Schema 自动生成工具定义的辅助宏。
///
/// 要求：
/// - 参数类型实现 `serde::Deserialize` 和 `schemars::JsonSchema`
/// - 函数体返回 `AdkResult<serde_json::Value>`
///
/// 用法示例：
///
/// ```rust
/// use rust_adk::prelude::*;
/// use serde::Deserialize;
/// use schemars::JsonSchema;
/// use serde_json::json;
///
/// #[derive(Deserialize, JsonSchema)]
/// struct GetWeatherArgs {
///     location: String,
/// }
///
/// rust_adk::adk_tool! {
///     pub fn get_weather(args: GetWeatherArgs) "获取某地天气" {
///         // 这里返回 AdkResult<serde_json::Value>
///         Ok(json!({
///             "report": format!("{} 现在 25 度，多云。", args.location),
///         }))
///     }
/// }
///
/// // 之后可以这样使用：
/// // let tool: std::sync::Arc<dyn Tool> = get_weather();
/// ```
#[macro_export]
macro_rules! adk_tool {
    (
        $(#[$meta:meta])*
        $vis:vis fn $fn_name:ident ( $arg_ident:ident : $arg_ty:ty ) $desc:literal $body:block
	    ) => {
        $(#[$meta])*
        $vis fn $fn_name() -> std::sync::Arc<dyn $crate::tool::Tool> {
            // 编译期检查参数类型是否满足约束
            fn _assert_bounds<T>()
            where
                T: serde::de::DeserializeOwned + schemars::JsonSchema,
            {
            }
            _assert_bounds::<$arg_ty>();

            // 使用 schemars 生成 JSON Schema
            let schema = schemars::schema_for!($arg_ty);
            let schema_value = serde_json::to_value(&schema.schema)
                .expect("failed to serialize JSON schema");

            // 构造工具执行闭包
            let func = move |value: serde_json::Value| {
                Box::pin(async move {
                    // 1. 反序列化参数
                    let $arg_ident: $arg_ty = match serde_json::from_value(value) {
                        Ok(v) => v,
                        Err(e) => {
                            return Err(Box::new(e)
                                as Box<dyn std::error::Error + Send + Sync>);
                        }
                    };

                    // 2. 执行业务逻辑，期望返回 AdkResult<serde_json::Value>
                    let res: $crate::error::AdkResult<serde_json::Value> =
                        (async move $body).await;

                    // 3. 将 AdkError 转换为 Box<dyn Error>
                    match res {
                        Ok(v) => Ok(v),
                        Err(e) => Err(
                            Box::new(e) as Box<dyn std::error::Error + Send + Sync>
                        ),
                    }
                })
                as std::pin::Pin<
                    Box<
                        dyn std::future::Future<
                                Output = Result<
                                    serde_json::Value,
                                    Box<dyn std::error::Error + Send + Sync>,
                                >,
                            > + Send,
                    >,
                >
            };

	            std::sync::Arc::new($crate::tool::FunctionTool::new(
	                stringify!($fn_name),
	                $desc,
	                schema_value,
	                func,
	            ))
	        }
	    };
	}

/// 定义带 [`ToolContext`](crate::tool::ToolContext) 访问能力的工具宏。
///
/// 与 [`adk_tool!`](macro@crate::adk_tool) 不同，本宏允许在工具实现中直接访问
/// `ToolContext`，适合需要读取会话状态或调用外部 `MemoryService` 的业务工具。
///
/// 要求：
/// - 参数类型实现 `serde::Deserialize` 和 `schemars::JsonSchema`
/// - 函数体返回 `AdkResult<serde_json::Value>`
///
/// 用法示例：
///
/// ```rust
/// use rust_adk::prelude::*;
/// use serde::Deserialize;
/// use schemars::JsonSchema;
/// use serde_json::json;
///
/// #[derive(Deserialize, JsonSchema)]
/// struct EchoProfileArgs {
///     key: String,
/// }
///
/// rust_adk::adk_ctx_tool! {
///     pub fn echo_profile(ctx, args: EchoProfileArgs)
///         "读取会话中指定的 profile:* 字段并返回。"
///     {
///         let value: Option<String> = ctx.memory_get(&args.key)?;
///         Ok(json!({
///             "key": args.key,
///             "value": value,
///         }))
///     }
/// }
/// ```
#[macro_export]
macro_rules! adk_ctx_tool {
    (
        $(#[$meta:meta])*
        $vis:vis fn $fn_name:ident ( $ctx_ident:ident, $arg_ident:ident : $arg_ty:ty )
        $desc:literal
        $body:block
    ) => {
        $(#[$meta])*
        $vis fn $fn_name() -> std::sync::Arc<dyn $crate::tool::Tool> {
            // 编译期检查参数类型是否满足约束
            fn _assert_bounds<T>()
            where
                T: serde::de::DeserializeOwned + schemars::JsonSchema,
            {
            }
            _assert_bounds::<$arg_ty>();

            #[derive(Clone)]
            struct GeneratedTool;

            #[async_trait::async_trait]
            impl $crate::tool::Tool for GeneratedTool {
                fn name(&self) -> &str {
                    stringify!($fn_name)
                }

                fn description(&self) -> &str {
                    $desc
                }

                fn parameters_schema(&self) -> serde_json::Value {
                    let schema = schemars::schema_for!($arg_ty);
                    serde_json::to_value(&schema.schema)
                        .expect("failed to serialize JSON schema")
                }

                async fn invoke(
                    &self,
                    $ctx_ident: &$crate::tool::ToolContext<'_>,
                    args: serde_json::Value,
                ) -> $crate::error::AdkResult<serde_json::Value> {
                    // 1. 反序列化参数
                    let $arg_ident: $arg_ty = serde_json::from_value(args).map_err(|e| {
                        $crate::error::AdkError::Config(format!(
                            "Invalid args for tool `{}`: {e}",
                            stringify!($fn_name)
                        ))
                    })?;

                    // 2. 执行业务逻辑，期望返回 AdkResult<serde_json::Value>
                    (async move $body).await
                }
            }

            std::sync::Arc::new(GeneratedTool)
        }
    };
}
