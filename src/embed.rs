//! Automatic embeddings: keeps the vector columns the owner named (`psyche.embed_column`, migration
//! 16) filled.
//!
//! One worker per database, held by an advisory lock, so two Psyches beside one database never embed
//! the same row twice. It wakes on `psyche_embed` (the tables' statement triggers send it) and
//! sweeps every minute in case a notification was missed or a failure is due a retry.
//!
//! Each batch goes through this Psyche's own `/ai/v1/embeddings` as the project's service, in
//! process: the same routing, budgets, request log and refusals as any caller's, so a model of
//! SnoutData AI's (the bridge) charges the person whose plan the bridge is on, and a provider key of
//! the project's own is held to the project's budgets.
//!
//! The vectors of two models never compare, so a column stops, with its reason in `last_error`,
//! when its model is gone or now points at another upstream than the one its vectors came from.
//! What a provider refused about one row (too long, say) sets that row aside until its text changes;
//! anything else stops the whole column for a while, doubling up to ten minutes.

use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_postgres::{AsyncMessage, Client, NoTls};
use tower::ServiceExt;

/// The most texts one call carries: what one Cohere call takes, and well inside OpenAI's limit.
pub const BATCH: usize = 96;
/// Batches one column gets in a row before the next column has its turn.
const TURN: usize = 20;
/// How often every column is looked at without being woken.
const SWEEP_EVERY: Duration = Duration::from_secs(60);
const RECONNECT_AFTER: Duration = Duration::from_secs(5);
const FIRST_BACKOFF: Duration = Duration::from_secs(15);
const MAX_BACKOFF: Duration = Duration::from_secs(600);
/// The largest reply read back: 96 vectors of 16,000 numbers as JSON.
const MAX_REPLY_BYTES: usize = 64 * 1024 * 1024;
/// "snout-pe", beside the migrations' "snout-ps".
const LOCK_KEY: i64 = 0x736e_6f75_742d_7065;

/// One automatic column, as the worker reads it.
#[derive(Debug, Clone)]
pub struct Column {
	pub id: i32,
	pub relation: String,
	pub model: String,
	pub upstream: String,
	pub input_type: Option<String>,
	pub dimensions: Option<i32>,
	/// What the model is now; None when it is gone or switched off.
	pub model_now: Option<String>,
	/// No error stands: the worker writes one whenever it waits, so none means someone cleared it
	/// (set the column up again, or Try again), and the wait is over.
	pub cleared: bool,
}

/// Why a call came back without vectors.
#[derive(Debug, PartialEq)]
pub enum CallError {
	/// The request itself was refused (a 4xx that is not about auth, budget or rate): about the
	/// texts sent, so a single text that gets it is set aside.
	Refused(String),
	/// Anything else: the column waits, `retry_after` when the gateway said how long.
	Failed(String, Option<Duration>),
}

/// Runs for as long as the process does.
pub async fn run(url: String, api: Router, jwt_secret: String) {
	loop {
		if let Err(error) = work(&url, &api, &jwt_secret).await {
			tracing::warn!(error = %crate::db_message(&error), "automatic embeddings lost their database connection; reconnecting");
		}
		tokio::time::sleep(RECONNECT_AFTER).await;
	}
}

async fn work(url: &str, api: &Router, secret: &str) -> Result<(), tokio_postgres::Error> {
	let mut config: tokio_postgres::Config = url.parse()?;
	config.application_name("snout-psyche embed");
	let (client, mut connection) = config.connect(NoTls).await?;
	let (woken, mut wakes) = tokio::sync::mpsc::unbounded_channel::<()>();
	let driver = tokio::spawn(async move {
		let mut messages = futures_util::stream::poll_fn(move |cx| connection.poll_message(cx));
		while let Some(message) = messages.next().await {
			match message {
				Ok(AsyncMessage::Notification(_)) => {
					if woken.send(()).is_err() {
						return;
					}
				}
				Ok(_) => {}
				Err(error) => {
					tracing::debug!(%error, "the embedding worker's connection closed");
					return;
				}
			}
		}
	});
	let result = async {
		// Another Psyche on this database embeds; this one waits its turn.
		loop {
			let locked: bool = client
				.query_one("SELECT pg_try_advisory_lock($1)", &[&LOCK_KEY])
				.await?
				.get(0);
			if locked {
				break;
			}
			tokio::time::sleep(SWEEP_EVERY).await;
		}
		client.batch_execute("LISTEN psyche_embed").await?;
		let mut waits: HashMap<i32, (Instant, Duration)> = HashMap::new();
		loop {
			let mut more = false;
			for column in load(&client).await? {
				if column.cleared {
					waits.remove(&column.id);
				}
				if waits
					.get(&column.id)
					.is_some_and(|(until, _)| *until > Instant::now())
				{
					continue;
				}
				match turn(&client, api, secret, &column).await? {
					Ok(full) => {
						more |= full;
						waits.remove(&column.id);
					}
					Err((message, retry_after)) => {
						let previous = waits.get(&column.id).map(|(_, delay)| *delay);
						let delay = retry_after.unwrap_or_else(|| {
							previous.map_or(FIRST_BACKOFF, |d| (d * 2).min(MAX_BACKOFF))
						});
						if previous.is_none() {
							tracing::warn!(
								column = column.id,
								relation = column.relation,
								error = message,
								"an automatic embedding column stopped; it is tried again later"
							);
						}
						client
							.execute(
								"UPDATE psyche.embed_columns SET last_error = $2, \
								 last_error_at = clock_timestamp() WHERE id = $1",
								&[&column.id, &message],
							)
							.await?;
						waits.insert(column.id, (Instant::now() + delay, delay));
					}
				}
			}
			if more {
				continue;
			}
			let next_due = waits
				.values()
				.map(|(until, _)| until.saturating_duration_since(Instant::now()))
				.min()
				.map_or(SWEEP_EVERY, |due| due.min(SWEEP_EVERY));
			if let Ok(None) = tokio::time::timeout(next_due, wakes.recv()).await {
				return Ok(());
			}
			// A burst of writes is one pass.
			while wakes.try_recv().is_ok() {}
		}
	}
	.await;
	driver.abort();
	result
}

/// The columns this Psyche may still write: one whose table is gone, or whose owner took the
/// column back without `unembed_column`, is left alone.
async fn load(client: &Client) -> Result<Vec<Column>, tokio_postgres::Error> {
	let rows = client
		.query(
			"SELECT c.id, c.relation::text, c.model, c.upstream, c.input_type, c.dimensions, \
			 (SELECT coalesce(m.upstream, m.name) FROM psyche.models m \
			  WHERE m.name = c.model AND m.enabled), c.last_error IS NULL \
			 FROM psyche.embed_columns c \
			 WHERE c.enabled AND has_column_privilege(c.relation, c.target::text, 'UPDATE') IS TRUE \
			 ORDER BY c.id",
			&[],
		)
		.await?;
	Ok(rows
		.iter()
		.map(|row| Column {
			id: row.get(0),
			relation: row.get(1),
			model: row.get(2),
			upstream: row.get(3),
			input_type: row.get(4),
			dimensions: row.get(5),
			model_now: row.get(6),
			cleared: row.get(7),
		})
		.collect())
}

/// Why a column cannot be embedded now, before anything is sent.
pub fn stopped(column: &Column) -> Option<String> {
	match &column.model_now {
		None => Some(format!(
			"The model {} is gone or switched off in this project's AI. Add it back, or point this column at another model with psyche.embed_column(..., reembed => true).",
			column.model
		)),
		Some(now) if *now != column.upstream => Some(format!(
			"The model {} now points at {now}, and this column's vectors came from {}: vectors of two models never compare. Point {} back at {}, or embed every row again with psyche.embed_column(..., reembed => true).",
			column.model, column.upstream, column.model, column.upstream
		)),
		Some(_) => None,
	}
}

type Turn = Result<bool, (String, Option<Duration>)>;

/// Up to [`TURN`] batches of one column. `Ok(true)` when there is more to do.
async fn turn(
	client: &Client,
	api: &Router,
	secret: &str,
	column: &Column,
) -> Result<Turn, tokio_postgres::Error> {
	if let Some(reason) = stopped(column) {
		return Ok(Err((reason, None)));
	}
	for _ in 0..TURN {
		let rows = client
			.query(
				"SELECT row_key::text, input FROM psyche.embed_claim($1, $2)",
				&[&column.id, &(BATCH as i32)],
			)
			.await?;
		if rows.is_empty() {
			return Ok(Ok(false));
		}
		let keys: Vec<String> = rows.iter().map(|r| r.get(0)).collect();
		let inputs: Vec<String> = rows.iter().map(|r| r.get(1)).collect();
		let mut kept_keys = Vec::new();
		let mut kept_inputs = Vec::new();
		let mut vectors = Vec::new();
		match call(api, secret, column, &inputs).await {
			Ok(found) => {
				kept_keys = keys;
				kept_inputs = inputs;
				vectors = found;
			}
			Err(CallError::Failed(message, retry_after)) => {
				return Ok(Err((message, retry_after)));
			}
			// One of the texts was refused: each alone, to set aside only the ones at fault.
			Err(CallError::Refused(message)) if inputs.len() == 1 => {
				set_aside(client, column.id, &keys[0], &inputs[0], &message).await?;
			}
			Err(CallError::Refused(batch)) => {
				let mut aside = Vec::new();
				for (key, input) in keys.into_iter().zip(inputs) {
					match call(api, secret, column, std::slice::from_ref(&input)).await {
						Ok(mut one) => {
							kept_keys.push(key);
							kept_inputs.push(input);
							vectors.append(&mut one);
						}
						Err(CallError::Refused(message)) => {
							// The first two alone refused as the batch was, and nothing
							// answered: the request is wrong for the model, not the texts.
							if vectors.is_empty() && aside.len() == 1 && message == batch {
								return Ok(Err((message, None)));
							}
							aside.push((key, input, message));
						}
						Err(CallError::Failed(message, retry_after)) => {
							return Ok(Err((message, retry_after)));
						}
					}
				}
				for (key, input, message) in aside {
					set_aside(client, column.id, &key, &input, &message).await?;
				}
			}
		}
		if !vectors.is_empty() {
			let stored = client
				.query_one(
					"SELECT psyche.embed_store($1, $2::text[]::jsonb[], $3, $4)",
					&[&column.id, &kept_keys, &kept_inputs, &vectors],
				)
				.await;
			match stored {
				Ok(_) => {}
				// The table refused the vectors (the wrong dimensions, a check of its own): the
				// column's problem, not the connection's.
				Err(error) if error.as_db_error().is_some() => {
					let mut message = format!(
						"{} refused the vectors: {}",
						column.relation,
						crate::db_message(&error)
					);
					if message.contains("dimensions") {
						message.push_str(". If the model can make shorter vectors, set dimensions in psyche.embed_column to the column's size.");
					}
					return Ok(Err((message, None)));
				}
				Err(error) => return Err(error),
			}
		}
		if rows.len() < BATCH {
			return Ok(Ok(false));
		}
	}
	Ok(Ok(true))
}

async fn set_aside(
	client: &Client,
	column: i32,
	key: &str,
	input: &str,
	error: &str,
) -> Result<(), tokio_postgres::Error> {
	client
		.execute(
			"INSERT INTO psyche.embed_failures (column_id, row_key, input_md5, error) \
			 VALUES ($1, $2::text::jsonb, md5($3), $4) \
			 ON CONFLICT (column_id, row_key) DO UPDATE SET input_md5 = excluded.input_md5, \
			 error = excluded.error, failed_at = clock_timestamp()",
			&[&column, &key, &input, &error],
		)
		.await?;
	Ok(())
}

/// What is sent for `inputs`.
pub fn request_body(column: &Column, inputs: &[String]) -> Value {
	let mut body = json!({"model": column.model, "input": inputs, "encoding_format": "float"});
	if let Some(input_type) = &column.input_type {
		body["input_type"] = json!(input_type);
	}
	if let Some(dimensions) = column.dimensions {
		body["dimensions"] = json!(dimensions);
	}
	body
}

/// One call to this Psyche's own `/ai/v1/embeddings`, as the project's service.
pub(crate) async fn call(
	api: &Router,
	secret: &str,
	column: &Column,
	inputs: &[String],
) -> Result<Vec<String>, CallError> {
	let now = SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.map_or(0, |d| d.as_secs());
	let token = crate::jwt::sign(
		&json!({"role": "service_role", "sub": "psyche-embed", "iat": now, "exp": now + 300}),
		secret,
	);
	let request = Request::post("/ai/v1/embeddings")
		.header(header::AUTHORIZATION, format!("Bearer {token}"))
		.header(header::CONTENT_TYPE, "application/json")
		.body(Body::from(request_body(column, inputs).to_string()))
		.map_err(|e| CallError::Failed(e.to_string(), None))?;
	let response = match api.clone().oneshot(request).await {
		Ok(response) => response,
		Err(never) => match never {},
	};
	let status = response.status();
	let retry_after = response
		.headers()
		.get(header::RETRY_AFTER)
		.and_then(|v| v.to_str().ok())
		.and_then(|v| v.trim().parse::<u64>().ok())
		.map(Duration::from_secs);
	let bytes = axum::body::to_bytes(response.into_body(), MAX_REPLY_BYTES)
		.await
		.map_err(|e| CallError::Failed(format!("The reply could not be read: {e}"), None))?;
	let reply: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
	if !status.is_success() {
		let message = reply
			.pointer("/error/message")
			.and_then(Value::as_str)
			.map_or_else(
				|| format!("The embeddings call failed ({status})."),
				str::to_string,
			);
		return Err(classify(status, message, retry_after));
	}
	vectors(&reply, inputs.len()).map_err(|m| CallError::Failed(m, None))
}

/// A refusal about the texts themselves, or one the column waits out.
pub fn classify(status: StatusCode, message: String, retry_after: Option<Duration>) -> CallError {
	let about_the_texts = matches!(
		status,
		StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNPROCESSABLE_ENTITY
	);
	if about_the_texts {
		CallError::Refused(message)
	} else {
		CallError::Failed(message, retry_after)
	}
}

/// The vectors of an OpenAI-shaped reply, in the inputs' order, as pgvector's text form.
pub fn vectors(reply: &Value, expected: usize) -> Result<Vec<String>, String> {
	let data = reply
		.get("data")
		.and_then(Value::as_array)
		.ok_or("The embeddings reply had no data.")?;
	let mut out: Vec<Option<String>> = vec![None; expected];
	for (position, item) in data.iter().enumerate() {
		let index = item
			.get("index")
			.and_then(Value::as_u64)
			.map_or(position, |i| i as usize);
		let numbers = item
			.get("embedding")
			.and_then(Value::as_array)
			.ok_or("An embedding in the reply was not a list of numbers.")?;
		let mut text = String::with_capacity(numbers.len() * 12);
		text.push('[');
		for (i, n) in numbers.iter().enumerate() {
			let n = n
				.as_f64()
				.ok_or("An embedding in the reply held something other than numbers.")?;
			if i > 0 {
				text.push(',');
			}
			text.push_str(&n.to_string());
		}
		text.push(']');
		let slot = out
			.get_mut(index)
			.ok_or("The embeddings reply had more vectors than texts sent.")?;
		*slot = Some(text);
	}
	out.into_iter()
		.collect::<Option<Vec<_>>>()
		.ok_or_else(|| "The embeddings reply had fewer vectors than texts sent.".to_string())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn column() -> Column {
		Column {
			id: 1,
			relation: "public.docs".into(),
			model: "embed".into(),
			upstream: "cohere.embed-multilingual-v3".into(),
			input_type: None,
			dimensions: None,
			model_now: Some("cohere.embed-multilingual-v3".into()),
			cleared: true,
		}
	}

	#[test]
	fn a_column_stops_when_its_model_points_elsewhere_or_is_gone() {
		assert_eq!(stopped(&column()), None);
		let moved = Column {
			model_now: Some("cohere.embed-v4:0".into()),
			..column()
		};
		let reason = stopped(&moved).unwrap();
		assert!(
			reason.contains("now points at cohere.embed-v4:0"),
			"{reason}"
		);
		assert!(reason.contains("never compare"), "{reason}");
		let gone = Column {
			model_now: None,
			..column()
		};
		assert!(stopped(&gone).unwrap().contains("gone or switched off"));
	}

	#[test]
	fn the_request_sends_input_type_and_dimensions_only_when_set() {
		let plain = request_body(&column(), &["a".into()]);
		assert_eq!(
			plain,
			json!({"model": "embed", "input": ["a"], "encoding_format": "float"})
		);
		let set = Column {
			input_type: Some("search_document".into()),
			dimensions: Some(1024),
			..column()
		};
		let body = request_body(&set, &["a".into(), "b".into()]);
		assert_eq!(body["input_type"], "search_document");
		assert_eq!(body["dimensions"], 1024);
		assert_eq!(body["input"], json!(["a", "b"]));
	}

	#[test]
	fn vectors_come_back_in_the_inputs_order() {
		let reply = json!({"data": [
			{"index": 1, "embedding": [0.5, -1.0]},
			{"index": 0, "embedding": [0.25, 2.0]},
		]});
		assert_eq!(
			vectors(&reply, 2).unwrap(),
			vec!["[0.25,2]".to_string(), "[0.5,-1]".to_string()]
		);
		assert!(vectors(&reply, 3).unwrap_err().contains("fewer"));
		assert!(vectors(&reply, 1).unwrap_err().contains("more"));
		assert!(
			vectors(&json!({"data": [{"index": 0, "embedding": "AAAA"}]}), 1)
				.unwrap_err()
				.contains("not a list")
		);
	}

	/// The whole loop against a real Postgres with pgvector (tests/db.sh), as a project has it:
	/// Psyche's role owns its schema and nothing else, the table belongs to another role and has
	/// RLS on, and the gateway is a fake that embeds a text as `[length, 1, 0]` and refuses any text
	/// holding REFUSE. Skipped without `PSYCHE_TEST_DATABASE_URL` or without pgvector.
	#[tokio::test]
	async fn a_column_is_kept_filled_for_its_model_only() {
		let Ok(admin_url) = std::env::var("PSYCHE_TEST_DATABASE_URL") else {
			return;
		};
		let admin = crate::log::connect(&admin_url).await.unwrap();
		let has_vector: i64 = admin
			.query_one(
				"SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'",
				&[],
			)
			.await
			.unwrap()
			.get(0);
		if has_vector == 0 {
			eprintln!("skipped: this Postgres has no pgvector");
			return;
		}
		let pid = std::process::id();
		let (database, psyche, owner, other) = (
			format!("psyche_embed_{pid}"),
			format!("psyche_role_{pid}"),
			format!("owner_role_{pid}"),
			format!("other_role_{pid}"),
		);
		for statement in [
			format!("DROP DATABASE IF EXISTS {database} WITH (FORCE)"),
			format!("CREATE DATABASE {database}"),
		] {
			admin.batch_execute(&statement).await.unwrap();
		}
		for role in [&psyche, &owner, &other] {
			admin
				.batch_execute(&format!(
					"DO $$ BEGIN CREATE ROLE {role} LOGIN PASSWORD 'test'; \
					 EXCEPTION WHEN duplicate_object THEN NULL; END $$"
				))
				.await
				.unwrap();
		}
		let url_as = |role: &str| {
			let mut url = url::Url::parse(&admin_url).unwrap();
			url.set_path(&format!("/{database}"));
			if role != "postgres" {
				url.set_username(role).unwrap();
				url.set_password(Some("test")).unwrap();
			}
			url.to_string()
		};
		let root = crate::log::connect(&url_as("postgres")).await.unwrap();
		root.batch_execute(&format!(
			"CREATE EXTENSION vector; CREATE SCHEMA psyche AUTHORIZATION {psyche}; \
			 GRANT CREATE ON SCHEMA public TO {owner}"
		))
		.await
		.unwrap();
		let mut as_psyche = crate::log::connect(&url_as(&psyche)).await.unwrap();
		crate::migrations::migrate(&mut as_psyche, crate::migrations::MIGRATIONS)
			.await
			.unwrap();
		as_psyche
			.batch_execute(
				"INSERT INTO psyche.providers (name, kind, base_url) VALUES ('p', 'openai', 'https://example.com/v1'); \
				 INSERT INTO psyche.models (name, provider, upstream) VALUES ('embed', 'p', 'up-1')",
			)
			.await
			.unwrap();
		let as_owner = crate::log::connect(&url_as(&owner)).await.unwrap();
		as_owner
			.batch_execute(
				"CREATE TABLE public.docs (id int PRIMARY KEY, body text, embedding vector(3), model text); \
				 ALTER TABLE public.docs ENABLE ROW LEVEL SECURITY; \
				 INSERT INTO public.docs (id, body) VALUES (1, 'hello'), (2, 'hi'), (3, '  ')",
			)
			.await
			.unwrap();
		let as_other = crate::log::connect(&url_as(&other)).await.unwrap();
		let refused = as_other
			.query_one(
				"SELECT psyche.embed_register('public.docs', 'body', 'embedding', 'embed', NULL, NULL, NULL, false)",
				&[],
			)
			.await
			.unwrap_err();
		assert!(
			crate::db_message(&refused).contains("sets up the table first"),
			"{refused}"
		);
		as_owner
			.query_one(
				"SELECT psyche.embed_column('public.docs', 'body', 'embedding', model => 'embed', \
				 model_column => 'model')",
				&[],
			)
			.await
			.unwrap();

		let fake = Router::new().route(
			"/ai/v1/embeddings",
			axum::routing::post(|body: axum::body::Bytes| async move {
				let body: Value = serde_json::from_slice(&body).unwrap();
				let inputs: Vec<String> = body["input"]
					.as_array()
					.unwrap()
					.iter()
					.map(|v| v.as_str().unwrap().to_string())
					.collect();
				if inputs.iter().any(|i| i.contains("REFUSE")) {
					return (
						StatusCode::BAD_REQUEST,
						axum::Json(json!({"error": {"message": "too long"}})),
					);
				}
				let data: Vec<Value> = inputs
					.iter()
					.enumerate()
					.map(|(i, text)| json!({"index": i, "embedding": [text.len(), 1, 0]}))
					.collect();
				(StatusCode::OK, axum::Json(json!({"data": data})))
			}),
		);
		let worker = tokio::spawn(run(url_as(&psyche), fake, "secret".into()));
		let wait_for = async |sql: &str| {
			for _ in 0..100 {
				// Null (a vector still empty) is not yet.
				let asked = format!("SELECT coalesce(({sql}), false)");
				if root.query_one(&asked, &[]).await.unwrap().get::<_, bool>(0) {
					return;
				}
				tokio::time::sleep(Duration::from_millis(100)).await;
			}
			let why: Option<String> = root
				.query_one(
					"SELECT string_agg(coalesce(last_error, '-'), '; ') FROM psyche.embed_columns",
					&[],
				)
				.await
				.unwrap()
				.get(0);
			panic!("never true: {sql} (last error: {why:?})");
		};
		let vector_of = async |id: i32| -> Option<String> {
			root.query_one(
				"SELECT embedding::text FROM public.docs WHERE id = $1",
				&[&id],
			)
			.await
			.unwrap()
			.get(0)
		};

		// The rows already there; the blank one is left alone.
		wait_for("SELECT count(*) = 2 FROM public.docs WHERE embedding IS NOT NULL").await;
		assert_eq!(vector_of(1).await.as_deref(), Some("[5,1,0]"));
		assert_eq!(vector_of(3).await, None);
		let model: Option<String> = root
			.query_one("SELECT model FROM public.docs WHERE id = 1", &[])
			.await
			.unwrap()
			.get(0);
		assert_eq!(model.as_deref(), Some("up-1"));

		// New text clears the vector in the same statement, then it is embedded again.
		let cleared: Option<String> = as_owner
			.query_one(
				"UPDATE public.docs SET body = 'hello there' WHERE id = 1 RETURNING embedding::text",
				&[],
			)
			.await
			.unwrap()
			.get(0);
		assert_eq!(cleared, None);
		wait_for("SELECT embedding::text = '[11,1,0]' FROM public.docs WHERE id = 1").await;
		// A writer that sets its own vector with the text keeps it.
		as_owner
			.batch_execute(
				"UPDATE public.docs SET body = 'mine', embedding = '[9,9,9]' WHERE id = 2",
			)
			.await
			.unwrap();
		assert_eq!(vector_of(2).await.as_deref(), Some("[9,9,9]"));

		// A row the model refuses is set aside; the others in its batch go in.
		as_owner
			.batch_execute(
				"INSERT INTO public.docs (id, body) VALUES (4, 'REFUSE me'), (5, 'fine')",
			)
			.await
			.unwrap();
		wait_for("SELECT embedding IS NOT NULL FROM public.docs WHERE id = 5").await;
		wait_for("SELECT count(*) = 1 FROM psyche.embed_failures").await;
		let status = as_owner
			.query_one(
				"SELECT failed, pending, model, upstream FROM psyche.embed_status()",
				&[],
			)
			.await
			.unwrap();
		assert_eq!(status.get::<_, i64>(0), 1);
		assert_eq!(status.get::<_, i64>(1), 1, "the row set aside still waits");
		assert_eq!(status.get::<_, String>(3), "up-1");
		assert_eq!(
			as_other
				.query("SELECT * FROM psyche.embed_status()", &[])
				.await
				.unwrap()
				.len(),
			0,
			"another role sees none of it"
		);

		// The model now points elsewhere: the column stops rather than mix vectors.
		as_psyche
			.batch_execute("UPDATE psyche.models SET upstream = 'up-2' WHERE name = 'embed'")
			.await
			.unwrap();
		as_owner
			.batch_execute("UPDATE public.docs SET body = 'changed' WHERE id = 5")
			.await
			.unwrap();
		wait_for("SELECT last_error LIKE '%never compare%' FROM psyche.embed_columns WHERE id = 1")
			.await;
		assert_eq!(vector_of(5).await, None);
		let refused = as_owner
			.query_one(
				"SELECT psyche.embed_column('public.docs', 'body', 'embedding', model => 'embed')",
				&[],
			)
			.await
			.unwrap_err();
		assert!(
			crate::db_message(&refused).contains("never compare"),
			"{refused}"
		);
		// Asked to, every row is embedded again with the new one.
		as_owner
			.query_one(
				"SELECT psyche.embed_column('public.docs', 'body', 'embedding', model => 'embed', \
				 model_column => 'model', reembed => true)",
				&[],
			)
			.await
			.unwrap();
		wait_for(
			"SELECT count(*) = 3 FROM public.docs WHERE model = 'up-2' AND embedding IS NOT NULL",
		)
		.await;

		// Stopped: the triggers and Psyche's access go, the vectors stay.
		as_owner
			.query_one(
				"SELECT psyche.unembed_column('public.docs', 'embedding')",
				&[],
			)
			.await
			.unwrap();
		let left: i64 = root
			.query_one(
				"SELECT (SELECT count(*) FROM psyche.embed_columns) \
				 + (SELECT count(*) FROM pg_trigger WHERE tgrelid = 'public.docs'::regclass AND NOT tgisinternal) \
				 + (SELECT count(*) FROM pg_policy WHERE polrelid = 'public.docs'::regclass)",
				&[],
			)
			.await
			.unwrap()
			.get(0);
		assert_eq!(left, 0);
		let can_write: bool = root
			.query_one(
				&format!(
					"SELECT has_column_privilege('{psyche}', 'public.docs', 'embedding', 'UPDATE')"
				),
				&[],
			)
			.await
			.unwrap()
			.get(0);
		assert!(!can_write);
		assert!(vector_of(1).await.is_some());

		worker.abort();
		drop((root, as_psyche, as_owner, as_other));
		admin
			.batch_execute(&format!("DROP DATABASE IF EXISTS {database} WITH (FORCE)"))
			.await
			.unwrap();
	}

	#[test]
	fn only_a_refusal_about_the_texts_sets_rows_aside() {
		assert_eq!(
			classify(StatusCode::BAD_REQUEST, "too long".into(), None),
			CallError::Refused("too long".into())
		);
		assert_eq!(
			classify(
				StatusCode::TOO_MANY_REQUESTS,
				"slow down".into(),
				Some(Duration::from_secs(7))
			),
			CallError::Failed("slow down".into(), Some(Duration::from_secs(7)))
		);
		for status in [
			StatusCode::UNAUTHORIZED,
			StatusCode::FORBIDDEN,
			StatusCode::PAYMENT_REQUIRED,
			StatusCode::NOT_FOUND,
			StatusCode::SERVICE_UNAVAILABLE,
		] {
			assert!(matches!(
				classify(status, "x".into(), None),
				CallError::Failed(..)
			));
		}
	}
}
