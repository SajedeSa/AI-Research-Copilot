import requests



class LocalLLM:


    def __init__(
        self,
        model="phi3:mini",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url



    def generate(
        self,
        prompt,
        temperature=0.0
    ):

        url = (
            f"{self.base_url}/api/generate"
        )


        payload = {

            "model": self.model,

            "prompt": prompt,

            "stream": False,


            "options": {

                "temperature": temperature,

                "top_p": 0.9,

                "repeat_penalty": 1.1

            }

        }



        try:

            response = requests.post(

                url,

                json=payload,

                timeout=180

            )


            response.raise_for_status()



            result = response.json()



            if "response" not in result:

                return (
                    "Error: Invalid response "
                    "received from Ollama."
                )



            return result["response"].strip()



        except requests.exceptions.ConnectionError:


            return (
                "Error: Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )



        except requests.exceptions.Timeout:


            return (
                "Error: Ollama request timed out."
            )



        except Exception as e:


            return (
                f"Error: {str(e)}"
            )