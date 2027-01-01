"""Open-RUA SDK session with an injected chat transport and the local X5 bridge."""
from dataclasses import asdict
import json
from time import monotonic
from types import SimpleNamespace

from backend.agent_policy import OpenController, TURNS, STEPS, STATUSES, action_spec, write
from uni_robot_agent.agents.contracts import AgentCapabilities, AgentResult
from uni_robot_agent.agents.tool_binding import DeliveredToolBinding
from uni_robot_agent.context.prompt import Prompt
from uni_robot_agent.events import AgentRunStarted, EventBus
from uni_robot_agent.execution import SerialToolExecutor, connect_execution_events
from uni_robot_agent.session import _run_agent
from uni_robot_agent.tools.episode import EpisodeTools
from uni_robot_agent.tools.toolkit import Toolkit, ToolOutput, ToolSpec, bind_tools


def read_call(response):
    calls = response['choices'][0]['message'].get('tool_calls') or []
    if len(calls) != 1:
        raise ValueError('Expected one robot tool call')
    call, = calls
    fn = call['function']
    yield dict(call_id=call['id'], name=fn['name'], arguments=json.loads(fn['arguments']))


class OpenAgent:
    model_protocol = 'chat'
    capabilities = AgentCapabilities(tool_event_source='execution')

    def __init__(self, ep, bus):
        self.ep = ep
        self.description = SimpleNamespace(environment=SimpleNamespace(metadata={'finish_statuses': STATUSES}))
        self.binding = DeliveredToolBinding(read_call, event_bus=bus)
        self.fatal = None
        self.formatter = OpenController(action_spec=action_spec(), planner=ep.open_plan,
                                       client=ep.client, env={'L4_INSPECT_MAX_LLM_CALLS': str(TURNS)})
        ep.start(self.formatter)
        self.formatter._messages[0]['content'] = (
            'You control a simulated dual-arm ARX X5 through Open-RUA. Estimate Cartesian targets '
            'from the three RGB views and calibrated robot readings. Check the reported arrival '
            f'error before acting. You have at most {TURNS} tool calls.\n' + self.formatter.action_spec.docs)

    def invoke(self, handler, **kwargs):
        return handler(**kwargs)

    def finalize(self, *, reason, status, summary):
        self.ep.status = 'finish' if status == 'success' else 'give_up'
        write(self.ep.out/'openrua_finish.json', dict(reason=reason, status=status, summary=summary))

    def move(self, **arguments):
        # Toolkit catches handler exceptions and would feed them to the model.
        # Propagate simulator failures to the coordinator instead of retrying.
        try:
            result = self.formatter._handle_motion('move_eef', arguments, self.ep.obs)
            if result.chunk is None:
                return ToolOutput(success=False, error=result.tool_result)
            start = self.ep.actions
            self.ep.execute(result.chunk)
            return ToolOutput(extra={'feedback': result.tool_result, 'steps': self.ep.actions - start})
        except Exception as exc:
            self.fatal = exc
            return ToolOutput(success=False, error='Simulation interrupted')

    def cancel(self, reason):
        self.binding.cancel()

    def close(self):
        self.binding.cancel()
        self.binding.drain()

    def finalize_without_provider(self, result, session_dir):
        write(session_dir/'openrua_agent.json', asdict(result))

    def run(self, *, prompt, task, toolkit, executor, max_turns, event_bus, session_dir, model_endpoint=None):
        ep, fmt, handler = self.ep, self.formatter, self.binding
        schemas = executor.get_tool_schemas()
        handler.configure_tools(schemas, ('',))
        handler.max_exchanges = max_turns
        tools = [dict(type='function', function=dict(name=s['name'], description=s['description'],
                                                      parameters=s['input_schema'])) for s in schemas]
        event_bus.emit(AgentRunStarted(integration='microwave', agent_backend='chat_tool_calling',
                                      instruction=task, model=ep.client.model))
        start, errors = monotonic(), 0
        while ep.decisions < max_turns and ep.actions < STEPS and not handler.finish_submitted:
            if errors == 0:
                if ep.decisions:
                    ep.capture()
                msg = fmt._observation_message(ep.obs)
                msg['content'][0]['text'] += '\n' + ep.obs.state['justrua_sensors']['text']
                msg['content'][0]['text'] += f'\nDecisions remaining: {max_turns - ep.decisions}'
                fmt._messages.append(msg)
            ctx = handler.request_context(None)
            before = monotonic()
            response = ep.client.complete(fmt._messages, tools)
            ep.decisions += 1
            fmt._calls = ep.decisions
            row = fmt._record_turn(response, policy_step=ep.obs.step, repair_attempt=errors,
                                    latency_s=monotonic()-before)
            write(session_dir/'agent_turns.json', fmt.transcript())
            try:
                reply = handler.prepare_response(response, response['id'], ctx.metadata)
            except (ValueError, KeyError, TypeError) as exc:
                row['validation_error'] = str(exc)
                write(session_dir/'agent_turns.json', fmt.transcript())
                fmt._messages.append(dict(role='user', content='Reply with exactly one valid robot tool call.'))
                errors += 1
                if errors == 3:
                    raise RuntimeError('Three malformed robot calls') from exc
                continue
            handler.response_written(reply)
            call, = reply.tool_calls
            name, args, call_id = call['name'], call['arguments'], call['call_id']
            row.update(tool=name, arguments=args)
            result = handler.dispatch(executor, dict(name=name, arguments=args,
                                                     _meta={'uni_robot_agent/call_id': call_id}))
            if self.fatal:
                raise self.fatal
            text = result['content'][-1]['text']
            row.update(accepted=not result['isError'], tool_result=text)
            fmt._messages.extend([response['choices'][0]['message'],
                                  dict(role='tool', tool_call_id=call_id, content=text)])
            write(session_dir/'agent_turns.json', fmt.transcript())
            errors = errors + 1 if result['isError'] else 0
        # A completion claim is only the model's declaration. PhysX is scored separately.
        return AgentResult(success=ep.status == 'finish', message=ep.status,
                           stop_reason=None if handler.finish_submitted else 'limit',
                           turns_used=ep.decisions, tool_calls=handler.tool_calls,
                           steps_used=ep.decisions+handler.tool_calls, elapsed_s=monotonic()-start)


def run_open(ep):
    bus, toolkit = EventBus(), Toolkit()
    agent = OpenAgent(ep, bus)
    move = agent.formatter._tools[0]['function']
    toolkit.set_event_bus(bus)
    toolkit.register_tools(bind_tools([ToolSpec(move['name'], move['description'], move['parameters'])],
                                      provider_id='microwave', handlers={'move_eef': agent.move}))
    toolkit.register_tools(EpisodeTools(agent).get_tools())
    executor = SerialToolExecutor(toolkit)
    connect_execution_events(executor, bus)
    try:
        result = _run_agent(agent, model_config=None, context_config={},
                            prompt=Prompt(system=agent.formatter._messages[0]['content'], user=ep.instruction),
                            task=ep.instruction, toolkit=toolkit, executor=executor,
                            max_turns=TURNS, event_bus=bus, session_dir=ep.out)
        if result.error:
            raise RuntimeError(result.error)
    finally:
        executor.close()
        toolkit.close()
        write(ep.out/'openrua_events.json', [dict(event=type(e).__name__, **asdict(e)) for e in bus.replay()])
