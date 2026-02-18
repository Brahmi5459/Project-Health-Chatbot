import logging
import json
from datetime import datetime, timedelta
from fastapi import FastAPI, Request, Depends, HTTPException, Form, File, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBasic
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware
import ibm_boto3
from ibm_botocore.client import Config
from apscheduler.schedulers.background import BackgroundScheduler
import os
import httpx
import secrets
from uuid import uuid4
from typing import Dict
from dotenv import load_dotenv
from langchain_ibm import WatsonxLLM
from pathlib import Path
import multiprocessing
from threading import Lock
import re
from fastapi import status
from typing import Optional
from openpyxl import load_workbook, Workbook
 
import pandas as pd
from fastapi.responses import StreamingResponse
import io
from io import BytesIO
 
feedback_df = pd.DataFrame(columns=[
    "message_id", "timestamp", "project_name", "question", "response", "feedback"
])
feedback_lock = Lock()
 
# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(processName)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
 
# Load environment variables
load_dotenv()
 
# App setup
app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SESSION_SECRET", "your-secret-key"))
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
security = HTTPBasic()
 
# Watsonx Config
llm = WatsonxLLM(
    model_id="ibm/granite-3-8b-instruct",
    apikey=os.getenv("WATSONX_API_KEY"),
    project_id=os.getenv("PROJECT_ID"),
    url="https://us-south.ml.cloud.ibm.com",
    params={
        "decoding_method": "greedy",
        "max_new_tokens": 2000,
        "min_new_tokens": 1,
        "repetition_penalty": 1
    }
)
 
# Authentication
VALID_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
VALID_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
 
users_db = {
    "admin": {"password": os.getenv("ADMIN_PASSWORD", "adminpass"), "role": "admin"},
    "user1": {"password": "user1pass", "role": "user"},
    "user2": {"password": "user2pass", "role": "user"},
}
 
file_user_map = {
    "user1": ["CO2 Wave 1B Extension-Test.xlsx"],
    "user2": ["Palmer Candy Company-Test.xlsx"]
}
 
# Chatbot Config
CHATBOT_ENDPOINT = "https://usecase2-chatbot.1w05rfyx166l.us-south.codeengine.appdomain.cloud"
 
# COS Config
BUCKET_NAME = "projecthealthbucket"
cos = ibm_boto3.client(
    "s3",
    ibm_api_key_id=os.getenv("COS_API_KEY"),
    ibm_service_instance_id=os.getenv("COS_INSTANCE_ID"),
    endpoint_url="https://s3.us-south.cloud-object-storage.appdomain.cloud",
    config=ibm_boto3.session.Config(signature_version="oauth")
)
 
# Constants
TEMP_DIR = Path("/mnt/data")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
LAST_UPDATES_FILE = TEMP_DIR / "last_known_updates.json"
SESSION_EXPIRE_MINUTES = 30
MAX_CHAT_HISTORY = 20
USER_SESSIONS: Dict[str, dict] = {}
file_lock = Lock()
 
class ChatRequest(BaseModel):
    agent: str
    message: str = ""
    is_suggestion_query: bool = False
    get_query_only: bool = False
 
class CurrentFileRequest(BaseModel):
    filename: str
 
class FeedbackItem(BaseModel):
    message_id: str
    question: str
    response: str
    feedback: str  # 'like' or 'dislike'
    timestamp: Optional[datetime] = None
    project_name: Optional[str] = None
 
class FeedbackResponse(BaseModel):
    success: bool
    message: Optional[str] = None
 
def analyze_risk_levels(text: str) -> dict:
    prompt = f"""
    Analyze the following project status text and identify risk levels for each paragraph.
 
    Instructions:
    - Return ONLY a JSON object with two keys:
      1. "analysis": list of dictionaries with:
         - "text": the exact paragraph text as provided (do NOT remove any formatting or content)
         - "status": ONLY one of these values: "risk", "completed", or "neutral"
      2. "sources": list of source sections (keep original formatting)
 
    Rules:
    - Use "risk" for any dangerous/delayed/overspent items
    - Use "completed" for finished/milestone/positive items
    - Use "neutral" for all other informational text
    - Keep the original text unchanged in the "text" field
    - Keep original source names exactly as they appear
    - Return PROPERLY FORMATTED JSON only
 
    Text:
    {text}
    """
   
    try:
        result = llm.generate([prompt])
        json_str = result.generations[0][0].text.strip()
        json_start = json_str.find('{')
        json_end = json_str.rfind('}') + 1
        if json_start == -1 or json_end == 0:
            raise ValueError("Invalid JSON format")
           
        data = json.loads(json_str[json_start:json_end])
        return {
            "analysis": [{
                "text": item.get("text", ""),  # Preserve original text
                "status": item.get("status", "neutral").lower()
                if item.get("status", "").lower() in ["risk", "completed", "neutral"]
                else "neutral"
            } for item in data.get("analysis", [])],
            "sources": data.get("sources", [])
        }
    except Exception as e:
        logger.error(f"Risk analysis error: {e}")
        return {
            "analysis": [{"text": text, "status": "neutral"}],  # Return original text on error
            "sources": []
        }
 
async def call_chatbot_endpoint(file_key: str, query: str) -> dict:
    async with httpx.AsyncClient() as client:
        try:
            # Load document
            await client.post(
                f"{CHATBOT_ENDPOINT}/load_documents",
                json={"file_key": file_key},
                timeout=60
            )
           
            # Get analysis
            response = await client.post(
                f"{CHATBOT_ENDPOINT}/ask",
                json={
                    "file_key": file_key,
                    "question": query,
                    "detailed": True
                },
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Chatbot error: {str(e)}")
            raise HTTPException(status_code=500, detail="Chatbot service error")
 
async def generate_watsonx_query(suggestion_type: str) -> str:
    prompts = {
        "summary": "Generate a concise project summary covering current status, deliverables, and milestones, starting with risk items.",
        "insights": "Highlight key insights, trends, or anomalies from the project's performance and data, starting with risk items.",
        "risks": "Identify and explain potential risks across financial, technical, and resource aspects of the project."
    }
    return prompts.get(suggestion_type, f"Analyze {suggestion_type}")
 
def verify_credentials(username: str, password: str) -> bool:
    user = users_db.get(username)
    if user and secrets.compare_digest(user["password"], password):
        return True
    return secrets.compare_digest(username, VALID_USERNAME) and secrets.compare_digest(password, VALID_PASSWORD)
 
def get_session(request: Request) -> dict:
    session_id = request.session.get("session_id")
    if not session_id or session_id not in USER_SESSIONS:
        raise HTTPException(status_code=401, detail="Invalid session")
   
    session = USER_SESSIONS[session_id]
    if (datetime.now() - session.get("last_active", datetime.now())) > timedelta(minutes=SESSION_EXPIRE_MINUTES):
        del USER_SESSIONS[session_id]
        raise HTTPException(status_code=401, detail="Session expired")
   
    session["last_active"] = datetime.now()
    return session
 
def get_current_user(request: Request) -> str:
    username = request.session.get("username")
    if username and username in users_db:
        return username
    raise HTTPException(status_code=401, detail="Unauthorized")
 
def get_user_role(username: str) -> str:
    return users_db[username]["role"]
 
def is_admin(username: str) -> bool:
    return get_user_role(username) == "admin"
 
def get_bucket_files(cos):
    response = cos.list_objects_v2(Bucket=BUCKET_NAME)
    return response.get("Contents", [])
 
 
@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackItem, request: Request):
    try:
        session = get_session(request)
        username = get_current_user(request)
 
        if feedback.feedback.lower() not in ['like', 'dislike']:
            raise HTTPException(400, detail="Invalid feedback type")
 
        if not feedback.timestamp:
            feedback.timestamp = datetime.now()
 
        logger.info(f"Feedback from {username}: {feedback.feedback}")
 
        # ✅ Store feedback in in-memory DataFrame
        with feedback_lock:
            global feedback_df
            feedback_df = pd.concat([
                feedback_df,
                pd.DataFrame([{
                    "timestamp": feedback.timestamp.isoformat(),
                    "message_id": feedback.message_id,
                    "question": feedback.question,
                    "response": feedback.response,  # This is already the clean response
                    "feedback": feedback.feedback,
                    "project_name": feedback.project_name  # ✅ added
 
                }])
            ], ignore_index=True)
 
        return {"success": True, "message": "Feedback recorded successfully"}
   
    except Exception as e:
        logger.error(f"Feedback error: {str(e)}")
        raise HTTPException(500, detail="Failed to record feedback")
 
@app.get("/download-feedback")
async def download_feedback(request: Request):
    try:
        username = get_current_user(request)
        if not is_admin(username):
            raise HTTPException(403, "Only admin can download feedback")
 
        with feedback_lock:
            global feedback_df
            if feedback_df.empty:
                raise HTTPException(404, "No feedback data available")
           
            feedback_df["question"].replace("", "File Insights", inplace=True)
 
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                feedback_df.to_excel(writer, index=False, sheet_name="Feedback")
 
            output.seek(0)
            return StreamingResponse(
                output,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={
                    "Content-Disposition": "attachment; filename=Feedback_Project_Health.xlsx"
                }
            )
    except Exception as e:
        logger.error(f"Download error: {e}")
        raise HTTPException(500, "Could not generate feedback Excel")
 
 
@app.get("/", response_class=RedirectResponse)
async def root():
    return RedirectResponse(url="/login")
 
@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})
 
@app.post("/login")
async def perform_login(request: Request, username: str = Form(...), password: str = Form(...)):
    if verify_credentials(username, password):
        session_id = str(uuid4())
        USER_SESSIONS[session_id] = {
            "username": username,
            "chat_history": [],
            "created_at": datetime.now(),
            "last_active": datetime.now()
        }
        request.session["username"] = username
        request.session["session_id"] = session_id
       
        response = RedirectResponse(url="/dashboard", status_code=303)
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            secure=True,
            samesite="lax",
            max_age=SESSION_EXPIRE_MINUTES * 60
        )
        return response
   
    return templates.TemplateResponse("login.html", {
        "request": request,
        "error": "Invalid credentials"
    })
 
@app.get("/logout")
async def logout(request: Request):
    session_id = request.session.get("session_id")
    if session_id in USER_SESSIONS:
        del USER_SESSIONS[session_id]
    request.session.clear()
    return RedirectResponse(url="/login")
 
@app.get("/dashboard", response_class=HTMLResponse)
async def render_dashboard(request: Request):
    try:
        session = get_session(request)
        username = get_current_user(request)
        role = get_user_role(username)
       
        files = get_bucket_files(cos) if is_admin(username) else file_user_map.get(username, [])
        files = [obj["Key"] if isinstance(obj, dict) else obj for obj in files]
       
        return templates.TemplateResponse("dashboard.html", {
            "request": request,
            "username": username,
            "role": role,
            "files": files,
            "chat_history": session["chat_history"]
        })
    except HTTPException:
        return RedirectResponse(url="/login")
 
@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    try:
        session = get_session(request)
        username = get_current_user(request)
 
        # ✅ Check file extension
        if not file.filename.lower().endswith(('.xlsx', '.pdf')):
            raise HTTPException(400, "Only .xlsx and .pdf files are allowed")
 
        # ✅ Read file contents into memory buffer (safe reuse)
        contents = await file.read()
        file_stream = BytesIO(contents)
 
        # ✅ Check file size (limit to 10MB)
        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(400, "File size exceeds 10MB limit")
 
        # ✅ Upload to IBM COS
        cos.upload_fileobj(file_stream, BUCKET_NAME, file.filename)
 
        # ✅ Update user-file mapping if not admin
        if not is_admin(username):
            file_user_map.setdefault(username, [])
            if file.filename not in file_user_map[username]:
                file_user_map[username].append(file.filename)
 
        return {"message": f"File {file.filename} uploaded successfully"}
 
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(500, f"Upload failed: {str(e)}")
 
@app.post("/set-current-file")
async def set_current_file(request: Request, file_req: CurrentFileRequest):
    try:
        session = get_session(request)
        session["current_file"] = file_req.filename
        return {"status": "success"}
    except HTTPException:
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
 
@app.get("/file-insights/{filename}")
async def get_file_insights(request: Request, filename: str):
    try:
        session = get_session(request)
        username = get_current_user(request)
 
        if not (is_admin(username) or filename in file_user_map.get(username, [])):
            raise HTTPException(403, "Access denied")
 
        prompt = """Provide a detailed summary of the project status, starting with a comprehensive explanation of potential risk items. Include all phases of the project, a detailed comparison of budget vs. actual spending with specific figures, time allocated vs. actual time spent with exact dates, risks identified in each phase with justifications, and an overall assessment of project health. Ensure the response includes all available numerical data and justifications for the conclusions. Do not summarize unless explicitly requested."""
        logger.info(f"Sending prompt to {filename}: {prompt}")
        response = await call_chatbot_endpoint(filename, prompt)
        logger.info(f"Received response: {response}")
 
        answer = response.get("answer", f"No insights for {filename}")
        # Basic cleanup to remove excessive bolding or fix formatting
        answer = answer.replace("****", "**")  # Normalize double bold to single
        answer = re.sub(r'\*\*(?!\w)', '', answer)  # Remove ** at start unless followed by word
        answer = re.sub(r'(?<!\w)\*\*', '', answer)  # Remove ** at end unless preceded by word
        risk_analysis = analyze_risk_levels(answer)
        message_id = str(uuid4())
 
        if "file_histories" not in session:
            session["file_histories"] = {}
        if filename not in session["file_histories"]:
            session["file_histories"][filename] = []
 
        session["file_histories"][filename].append({
            "sender": "bot",
            "message": answer,
            "timestamp": datetime.now().isoformat(),
            "risk_analysis": risk_analysis,
            "message_id": message_id
        })
 
        return {
            "response": answer,
            "risk_analysis": risk_analysis,
            "message_id": message_id
        }
    except Exception as e:
        logger.error(f"File insights error: {str(e)}")
        raise HTTPException(500, str(e))
 
@app.post("/ask-agent")
async def ask_agent(chat_request: ChatRequest, request: Request):
    try:
        session = get_session(request)
        current_file = session.get("current_file")
 
        if not current_file:
            return {
                "answer": "Please select a file first",
                "risk_analysis": [],
                "message_id": str(uuid4())
            }
 
        if chat_request.is_suggestion_query:
            prompt = await generate_watsonx_query(chat_request.agent)
            if chat_request.get_query_only:
                return {
                    "generated_query": prompt,
                    "message_id": str(uuid4())
                }
            response = await call_chatbot_endpoint(current_file, prompt)
        else:
            response = await call_chatbot_endpoint(current_file, chat_request.message)
 
        answer = response.get("answer", "No response available")
        risk_analysis = analyze_risk_levels(answer)
        message_id = str(uuid4())
 
        if "file_histories" not in session:
            session["file_histories"] = {}
        if current_file not in session["file_histories"]:
            session["file_histories"][current_file] = []
 
        session["file_histories"][current_file].append({
            "sender": "bot",
            "message": answer,
            "timestamp": datetime.now().isoformat(),
            "risk_analysis": risk_analysis,
            "message_id": message_id
        })
 
        return {
            "answer": answer,
            "risk_analysis": risk_analysis,
            "message_id": message_id
        }
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(500, str(e))
   
@app.get("/chat-history")
async def get_chat_history(request: Request):
    try:
        session = get_session(request)
        current_file = session.get("current_file")
        histories = session.get("file_histories", {})
        return {"chat_history": histories.get(current_file, [])}
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
 
@app.post("/clear-chat-history")
async def clear_chat_history(request: Request):
    try:
        session = get_session(request)
        session["chat_history"] = []
        return {"message": "Chat history cleared"}
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
 
@app.get("/list-files")
async def list_files():
    objects = get_bucket_files(cos)
    return [obj["Key"] for obj in objects if obj["Key"].endswith(".xlsx")]
 
@app.get("/download/{filename}")
async def download_file(filename: str):
    try:
        response = cos.get_object(Bucket=BUCKET_NAME, Key=filename)
        return StreamingResponse(
            response["Body"],
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception as e:
        logger.error(f"Download error: {str(e)}")
        raise HTTPException(404, "File not found")
 
def run_scheduler():
    scheduler = BackgroundScheduler()
    scheduler.add_job(refresh_files, "interval", minutes=3)
    scheduler.start()
    while True:
        pass
 
async def update_excel_feedback(feedback: FeedbackItem):
    """
    Helper function to update Excel with feedback data
    """
    EXCEL_URL = "https://itellicloud-my.sharepoint.com/:x:/r/personal/brahmananda_upparapalli_bs_nttdata_com/Documents/Feedback%20-%20Project%20Health.xlsx?d=w35d39268111a41d79c761eb3b487c66e&csf=1&web=1&e=lZnm4G"
   
    try:
        # Example using httpx (replace with your actual Excel integration)
        async with httpx.AsyncClient() as client:
            response = await client.post(
                EXCEL_URL,
                json={
                    "message_id": feedback.message_id,
                    "timestamp": feedback.timestamp.isoformat(),
                    "question": feedback.question,
                    "response": feedback.response,
                    "feedback": feedback.feedback
                }
            )
            response.raise_for_status()
        return True
    except Exception as e:
        logger.error(f"Excel update failed: {str(e)}")
        return False
 
def refresh_files():
    try:
        objects = get_bucket_files(cos)
        for obj in objects:
            file_key = obj["Key"]
            local_path = TEMP_DIR / file_key
            cos.download_file(BUCKET_NAME, file_key, str(local_path))
    except Exception as e:
        logger.error(f"Sync error: {str(e)}")
 
if __name__ == "__main__":
    multiprocessing.Process(target=run_scheduler).start()
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)