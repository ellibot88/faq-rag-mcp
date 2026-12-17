//! stdio MCP server. Same tool name and JSON contract as `mcp_server.py`.
//! Logs go to stderr. A missing API key exits before the process serves.

use std::sync::Arc;

use rmcp::handler::server::wrapper::Parameters;
use rmcp::transport::stdio;
use rmcp::{schemars, tool, tool_handler, tool_router, Json, ServerHandler, ServiceExt};
use tokio::sync::Mutex;
use tracing_subscriber::EnvFilter;

use faq_rag_mcp::openai::{self, http_client};
use faq_rag_mcp::{
    l2_normalize, load_settings, require_api_key, validate_question, validate_top_k, Index,
};

fn default_top_k() -> i64 {
    4
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct AskParams {
    /// Natural-language question about the company FAQ.
    question: String,
    /// How many chunks to retrieve before the similarity cutoff. Default 4. Integers 1 through 10.
    #[serde(default = "default_top_k")]
    top_k: i64,
}

#[derive(Debug, serde::Serialize, schemars::JsonSchema)]
struct FaqAnswer {
    /// Grounded answer, or a refusal if the FAQ does not cover the question.
    answer: String,
    /// FAQ filenames used, most relevant first. Empty when the tool refuses.
    sources: Vec<String>,
}

#[derive(Clone)]
struct FaqServer {
    http: reqwest::Client,
    index: Arc<Mutex<Option<Index>>>,
}

#[tool_router]
impl FaqServer {
    fn new() -> Result<Self, String> {
        let settings = load_settings()?;
        Ok(Self {
            http: http_client(settings.timeout_secs)?,
            index: Arc::new(Mutex::new(None)),
        })
    }

    #[tool(description = "Answer an employee question about TechFlow's policies and processes, using only the company FAQ files. Covers HR (time off, holidays, leave, payroll, benefits and 401(k), onboarding, offboarding, reviews, compensation, hiring), IT and security (passwords, SSO, MFA, equipment, software and access requests, incidents, AI tools), finance (expenses, travel, corporate cards, purchasing, vendors, budgets, customer billing), legal and conduct (contracts, NDAs, records, privacy, conflicts of interest, gifts, reporting concerns) and the workplace (office, remote work, safety, communication, sales and support escalations). Returns a grounded answer and the filenames it actually used. If the FAQ does not cover the question, the answer is a refusal and sources is empty.")]
    async fn ask_faq(
        &self,
        Parameters(AskParams { question, top_k }): Parameters<AskParams>,
    ) -> Result<Json<FaqAnswer>, String> {
        // Err(String) is a tool error the client can read. A protocol error
        // would hide the message.
        self.answer(question, Some(top_k)).await.map(|answer| {
            Json(FaqAnswer {
                answer: answer.answer,
                sources: answer.sources,
            })
        })
    }

    async fn answer(
        &self,
        question: String,
        top_k: Option<i64>,
    ) -> Result<faq_rag_mcp::Answer, String> {
        let question = validate_question(&question)?;
        let k = validate_top_k(top_k)?;
        let settings = load_settings()?;
        let index = self.index_for(&settings).await?;
        let raw = openai::embed(&self.http, &settings, &[question.clone()]).await?;
        let query = l2_normalize(raw.first().ok_or("Embedding API returned no data")?)?;
        let Some((context, allowed)) = faq_rag_mcp::select_context(
            k,
            &index,
            &query,
            settings.min_score,
            settings.score_gap,
        )?
        else {
            return Ok(faq_rag_mcp::Answer {
                answer: faq_rag_mcp::REFUSAL.to_string(),
                sources: Vec::new(),
            });
        };
        let generated = openai::generate(&self.http, &settings, &context, &question).await?;
        if faq_rag_mcp::is_refusal(&generated) {
            return Ok(faq_rag_mcp::Answer {
                answer: faq_rag_mcp::REFUSAL.to_string(),
                sources: Vec::new(),
            });
        }
        let sources = faq_rag_mcp::cited_sources(&generated, &allowed);
        Ok(faq_rag_mcp::Answer {
            answer: generated,
            sources,
        })
    }

    async fn index_for(&self, settings: &faq_rag_mcp::Settings) -> Result<Index, String> {
        let mut guard = self.index.lock().await;
        let stale = guard
            .as_ref()
            .map(|index| index.embed_model != settings.embed_model)
            .unwrap_or(true);
        if stale {
            *guard = Some(openai::load_index(&self.http, settings).await?);
        }
        Ok(guard.as_ref().unwrap().clone())
    }
}

#[tool_handler(name = "faq-rag", version = "0.1.0", instructions = "This server answers from TechFlow's company FAQ: about 50 files of HR, IT, finance, legal and workplace processes. Use ask_faq for any question about how things work at TechFlow. It will refuse questions the FAQ does not cover.")]
impl ServerHandler for FaqServer {}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    if let Err(err) = require_api_key() {
        eprintln!("{err}");
        std::process::exit(1);
    }
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")))
        .init();

    let server = FaqServer::new().unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let running = server.serve(stdio()).await.inspect_err(|err| {
        eprintln!("serving error: {err}");
    })?;
    running.waiting().await?;
    Ok(())
}
