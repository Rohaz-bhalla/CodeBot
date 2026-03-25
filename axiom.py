import os
import sys
import json
import subprocess
from pathlib import Path
from typing import Optional
from openai import OpenAI
from pydantic import BaseModel, Field

# -------------------------------------------------------------------
# 1. SETUP PATHS FOR APP BUNDLING (PyInstaller Compatibility)
# -------------------------------------------------------------------
if getattr(sys, 'frozen', False):
    # If the application is run as a bundled executable
    BASE_DIR = Path(sys._MEIPASS)
else:
    # If the application is run as a normal python script
    BASE_DIR = Path(__file__).parent

CONFIG_FILE = "config.json"
PROMPTS_DIR = BASE_DIR / "prompts"
PROMPT_FILE = PROMPTS_DIR / "system_prompt.txt"

# -------------------------------------------------------------------
# 2. CONFIGURATION & PROMPT MANAGEMENT
# -------------------------------------------------------------------
def get_config():
    """Asks the user for API credentials on first run and saves them."""
    if not os.path.exists(CONFIG_FILE):
        print("\n🚀 Welcome to CodeBot! Let's set up your environment.")
        print("You only need to do this once. Your keys will be saved in config.json locally.\n")
        
        api_key = input("Enter your API Key: ").strip()
        base_url = input("Enter Base URL (e.g., https://openrouter.ai/api/v1): ").strip()
        
        config = {"api_key": api_key, "base_url": base_url}
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=4)
        print("\n✅ Configuration saved to config.json!\n")
        return config
    
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)

def load_system_prompt():
    """Loads the system prompt from a file, creating a default one if missing."""
    if not PROMPT_FILE.exists():
        os.makedirs(PROMPTS_DIR, exist_ok=True)
        default_prompt = """You're an expert AI Assistant in resolving user queries using chain of thought.
    You work on START, PLAN and OUPUT steps.
    You need to first PLAN what needs to be done. The PLAN can be multiple steps.
    Once you think enough PLAN has been done, finally you can give an OUTPUT.
    You can also call a tool if required from the list of available tools.
    for every tool call wait for the observe step which is the output from the called tool.

    Rules:
    - Strictly Follow the given JSON output format
    - Only run one step at a time.
    - The sequence of steps is START (where user gives an input), PLAN (That can be multiple times) and finally OUTPUT (which is going to the displayed to the user).

    Output JSON Format:
    { "step": "START" | "PLAN" | "OUTPUT" | "TOOL", "content": "string", "tool": "string", "input": "string" }

    Available Tools:
    
    - run_command(cmd: str): Takes a system linux command as string and executes the command on user's system and returns the output from that command
    
    Example 1:
    START: Hey, Can you solve 2 + 3 * 5 / 10
    PLAN: { "step": "PLAN": "content": "Seems like user is interested in math problem" }
    PLAN: { "step": "PLAN": "content": "looking at the problem, we should solve this using BODMAS method" }
    PLAN: { "step": "PLAN": "content": "Yes, The BODMAS is correct thing to be done here" }
    PLAN: { "step": "PLAN": "content": "first we must multiply 3 * 5 which is 15" }
    PLAN: { "step": "PLAN": "content": "Now the new equation is 2 + 15 / 10" }
    PLAN: { "step": "PLAN": "content": "We must perform divide that is 15 / 10  = 1.5" }
    PLAN: { "step": "PLAN": "content": "Now the new equation is 2 + 1.5" }
    PLAN: { "step": "PLAN": "content": "Now finally lets perform the add 3.5" }
    PLAN: { "step": "PLAN": "content": "Great, we have solved and finally left with 3.5 as ans" }
    OUTPUT: { "step": "OUTPUT": "content": "3.5" }

    Example 2:
    START: What is the weather of Delhi?
    PLAN: { "step": "PLAN": "content": "Seems like user is interested in getting weather of Delhi in India" }
    PLAN: { "step": "PLAN": "content": "Lets see if we have any available tool from the list of available tools" }
    PLAN: { "step": "PLAN": "content": "Great, we have get_weather tool available for this query." }
    PLAN: { "step": "PLAN": "content": "I need to call get_weather tool for delhi as input for city" }
    PLAN: { "step": "TOOL": "tool": "get_weather", "input": "delhi" }
    PLAN: { "step": "OBSERVE": "tool": "get_weather", "output": "The temp of delhi is cloudy with 20 C" }
    PLAN: { "step": "PLAN": "content": "Great, I got the weather info about delhi" }
    OUTPUT: { "step": "OUTPUT": "content": "The cuurent weather in delhi is 20 C with some cloudy sky." }
"""
        with open(PROMPT_FILE, "w") as f:
            f.write(default_prompt)
        print(f"📄 Created default system prompt at: {PROMPT_FILE}")
        return default_prompt
    
    with open(PROMPT_FILE, "r") as f:
        return f.read()

# -------------------------------------------------------------------
# 3. TOOLS & MODELS
# -------------------------------------------------------------------
def run_command(cmd: str):
    try:
        result = subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT)
        return result
    except Exception as e:
        return f"Error executing command: {str(e)}"

available_tools = {
    "run_command": run_command
}

class MyOutputFormat(BaseModel):
    step: str = Field(..., description="The ID of the step: PLAN, OUTPUT, or TOOL")
    content: Optional[str] = Field(None, description="Your thought or final response")
    tool: Optional[str] = Field(None, description="The name of tool to call")
    input: Optional[str] = Field(None, description="The input for the tool")

# -------------------------------------------------------------------
# 4. MAIN APPLICATION LOOP
# -------------------------------------------------------------------
def main():
    # Load config and initialize client
    config = get_config()
    client = OpenAI(
        api_key=config["api_key"], 
        base_url=config["base_url"]
    )

    # Load the dynamic system prompt
    system_prompt = load_system_prompt()
    message_history = [{"role": "system", "content": system_prompt}]

    while True:
        try:
            user_query = input("\n👉🏻 ")
            if user_query.lower() in ['exit', 'quit']:
                print("Goodbye! 👋")
                break
                
            message_history.append({"role": "user", "content": user_query})
        
            # Agent Thought Loop
            while True:
                response = client.chat.completions.create(
                    model="gpt-5-nano",
                    response_format={"type": "json_object"},
                    messages=message_history
                )
        
                raw_result = response.choices[0].message.content
                message_history.append({"role": "assistant", "content": raw_result})
                
                try:
                    parsed_dict = json.loads(raw_result)
                    parsed_result = MyOutputFormat(**parsed_dict)
                except json.JSONDecodeError:
                    print(f"❌ Failed to parse JSON. Raw output: {raw_result}")
                    break
                except Exception as e:
                    print(f"❌ Validation Error: {e}")
                    break
        
                if parsed_result.step == "TOOL":
                    tool_name = parsed_result.tool
                    tool_input = parsed_result.input
                    print(f"🛠️  Calling Tool: {tool_name}({tool_input})")
        
                    if tool_name in available_tools:
                        output = available_tools[tool_name](tool_input)
                    else:
                        output = f"Error: Tool '{tool_name}' not found."
                        
                    print(f"👁️  Observation: {output}")
        
                    message_history.append({
                        "role": "user", 
                        "content": f"OBSERVE: Tool {tool_name} returned: {output}"
                    })
                    continue 
        
                elif parsed_result.step == "PLAN":
                    print(f"🧠 {parsed_result.content}")
                    continue
        
                elif parsed_result.step == "OUTPUT":
                    print(f"🤖 {parsed_result.content}")
                    break 

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break

if __name__ == "__main__":
    main()