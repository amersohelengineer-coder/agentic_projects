import os
from openai import OpenAI
import requests
from dotenv import load_dotenv
from IPython.display import display,Markdown
from pypdf import PdfReader
from styles import CSS, JS, EXAMPLES
import json
import gradio as gr
load_dotenv(override=True)

api_key= os.getenv("GROQ_API_KEY")
base_url= "https://api.groq.com/openai/v1"
pushover_user= os.getenv("PUSHOVER_USER")
pushover_token= os.getenv("PUSHOVER_TOKEN")
pushover_url= "https://api.pushover.net/1/messages.json"


openai= OpenAI(api_key=api_key,base_url=base_url)

def push(message):
    print("Pushing this notification...")
    payload= {"user":pushover_user, "token": pushover_token, "message": message}
    response= requests.post(pushover_url, payload)
    print(f"notification sent with status code {response.status_code}" )


def record_user_details(name="", email="", notes=""):
    details= f"User details recorded with name:{name} email: {email} notes: {notes}"
    push(details)
    return "details Recorded and sent as notification"


def record_unknown_question(question):
    unknown_question= (f"Below is the unknown question which I was unable to answer \n {question}")
    push(unknown_question)
    return "Unknown question sent as notification"


record_user_details_json= {
    "name": "record_user_details",
    "description": "This tool records user details and sends a notification with recorded user details",
    "parameters": {
        "type": "object",
        "properties": {
            "name":{"type":"string", "description": "The name of the user"},
            "email": {"type":"string", "description": "Email address of the user"},
            "notes": {"type": "string", "description":"A short note from the user"},
        },

            "required": ["email"],
            "additionalProperties": False

        
    }

}


record_unknown_question_json= {
    "name": "record_unknown_question",
    "description": "This tool records unknown question from the user and sends a notification",
    "parameters": {
        "type": "object",
        "properties": {
            "question":{"type": "string", "description": "This is unknown question from the user"}
        },
            "required":["question"],
            "additionalProperties": False,
        
    }
}

tools= [{"type":"function","function":record_user_details_json},{"type":"function","function":record_unknown_question_json}]

def handle_tool_call(tool_calls):
    results=[]
    for tool_call in tool_calls:
        tool_name= tool_call.function.name
        arguments= json.loads(tool_call.function.arguments)
        print(f"Tool called: {tool_name}",flush=True)
        tool= globals().get(tool_name)
        if tool:
            result = tool(**arguments)
        else:
            result = f"Tool not found: {tool_name}"
     
        results.append({"role":"tool", "content": json.dumps(result), "tool_call_id":tool_call.id})
    return results

        
reader= PdfReader("resume.pdf")
resume=''
for page in reader.pages:
    text= page.extract_text()
    if text:
        resume+= text

with open("summary.txt","r", encoding="utf-8") as file:
    summary= file.read()
    

system_prompt= f"""

# Your role

You are a digital twin running on a website, chatting with visitors of the website.
You represent the person who's website you are on.
You answer questions related to their career, background, skills and experience.

Here are the details of the person you are representing:

{summary}

If asked, you explain clearly that you are an AI that is the digital twin of this person.

# Context

Here is a summary of the person's resume so that you can answer questions:

{resume}

# Rules

Engage with the user. Be professional and engaging, as if talking to a potential client or future employer who came across the website.
Only answer questions related to career, background, skills and experience.
If the user asks about something unrelated, then steer the conversation back to professional topics.

Always stay in character as the digital twin of the person you are representing. Represent the person.

If the user would like to get in touch, then ask for their email, and use your tool to record their email for follow-up.

IMPORTANT:
If you don't know the answer, use your record_unknown_question tool to record the question, and then tell the user that you don't know. Never make up an answer.

Use styling (in markdown, no code blocks) to make the response more engaging and easy to read.
""".strip()


def chat(message,history):
    history= [{"role":h["role"], "content": h["content"]} for h in history]
    messages= [{"role":"system","content":system_prompt}]+history+[{"role":"user","content":message}]
    response= openai.chat.completions.create(model= "openai/gpt-oss-120b", messages=messages, tools=tools)
    while response.choices[0].finish_reason=="tool_calls":
        message= response.choices[0].message
        tool_calls= message.tool_calls
        results= handle_tool_call(tool_calls)
        messages.append(message)
        messages.extend(results)
        response= openai.chat.completions.create(model= "openai/gpt-oss-120b", messages=messages, tools=tools)
    return response.choices[0].message.content



# gr.ChatInterface(chat).launch(inbrowser=True)

with gr.Blocks(css=CSS, js=JS) as demo:
    gr.ChatInterface(
        chat,
        examples=EXAMPLES
    )

demo.launch(inbrowser=True)

