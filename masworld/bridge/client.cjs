'use strict'

// The Python runner owns the disposable local server. This bridge accepts
// typed builder actions on stdin and never forwards text to the game console.
const readline = require('node:readline')
const { setTimeout: sleep } = require('node:timers/promises')
const mineflayer = require('mineflayer')
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')
const version = '1.19.2'
const registry = require('minecraft-data')(version)
const builders = new Map()
const directions = { north: 'N', south: 'S', east: 'E', west: 'W' }
const yaw = { N: 0, E: -Math.PI / 2, S: Math.PI, W: Math.PI / 2 }
const facePlayer = new Set(['chest', 'furnace', 'dispenser', 'piston', 'sticky_piston',
  'end_portal_frame', 'oak_trapdoor'])
const wallFace = { N: [0, 0, -1], E: [1, 0, 0], S: [0, 0, 1], W: [-1, 0, 0] }
const air = new Set(['air', 'cave_air', 'void_air'])
const changes = new Set()
let observer
let failure
let closing = false

function checked () {
  if (failure) throw new Error(failure)
}

async function join (port, name) {
  const bot = mineflayer.createBot({
    host: '127.0.0.1', port, username: name, version, auth: 'offline',
    hideErrors: true, checkTimeoutInterval: 60000
  })
  bot.on('end', () => { if (!closing) failure = name + ' disconnected' })
  bot.on('kicked', () => { failure = name + ' was disconnected by the server' })
  bot.on('error', err => { failure = name + ': ' + err.message })
  if (name !== 'build_judge') bot.loadPlugin(pathfinder)
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Spawn timeout for ' + name)), 25000)
    bot.once('spawn', () => { clearTimeout(timer); resolve() })
    bot.once('end', () => { clearTimeout(timer); reject(new Error(failure || 'Spawn failed')) })
  })
  if (name !== 'build_judge') {
    const moves = new Movements(bot)
    moves.canDig = false
    moves.allow1by1towers = false
    moves.allowParkour = false
    moves.scafoldingBlocks = []
    bot.pathfinder.setMovements(moves)
    bot.pathfinder.thinkTimeout = 4000
  }
  return bot
}

function itemCounts (items) {
  const inv = {}
  for (const item of items) inv[item.name] = (inv[item.name] || 0) + item.count
  return inv
}

function coord (p) { return [p.x, p.y, p.z] }

function record (block) {
  const props = block.getProperties()
  return {
    position: coord(block.position),
    name: block.name,
    facing: directions[props.facing] || props.axis || 'A'
  }
}

function observe (bot) {
  const home = bot.entity.position.floored()
  const blocks = []
  for (let y = -1; y <= 2; y++) {
    for (let z = -2; z <= 2; z++) {
      for (let x = -2; x <= 2; x++) {
        const block = bot.blockAt(home.offset(x, y, z), false)
        if (block && !air.has(block.name) && block.position.y >= 103) blocks.push(record(block))
      }
    }
  }
  return {
    position: coord(home), inventory: itemCounts(bot.inventory.items()),
    held_item: bot.heldItem?.name ?? null,
    local_readback: blocks.slice(0, 48)
  }
}

async function place (bot, a, pos) {
  const dest = bot.blockAt(pos)
  if (!dest || !air.has(dest.name)) throw new Error('Destination unavailable or occupied')
  const item = bot.inventory.items().find(x => x.name === a.item_name)
  if (!item) throw new Error('Item missing from inventory')
  const faces = [new Vec3(0, 1, 0), new Vec3(1, 0, 0), new Vec3(-1, 0, 0),
    new Vec3(0, 0, 1), new Vec3(0, 0, -1), new Vec3(0, -1, 0)]
  const options = { swingArm: 'right' }
  if (Object.hasOwn(yaw, a.facing)) {
    // Wait for the server-facing rotation. Forced look can return before the next physics tick.
    const angle = yaw[a.facing] + (facePlayer.has(a.item_name) ? Math.PI : 0)
    await bot.look(angle, 0)
    if (a.item_name === 'ladder') faces.splice(0, faces.length, new Vec3(...wallFace[a.facing]))
    options.forceLook = 'ignore'
  }
  for (const face of faces) {
    if (['x', 'y', 'z'].includes(a.facing) && face[a.facing] === 0) continue
    const source = bot.blockAt(pos.minus(face))
    if (!source || source.boundingBox !== 'block') continue
    await bot.equip(item, 'hand')
    await bot._placeBlockWithOptions(source, face, options)
    const block = bot.blockAt(pos)
    // The builder can see its own server acknowledgement before the spectator.
    // Trigger an independent snapshot check, never infer the score from the ack.
    if (block && !air.has(block.name)) changes.add(pos.toString())
    if (!block) throw new Error('Placement readback unavailable')
    const actual = record(block)
    const orientationMatches = a.facing === 'A' || actual.facing === a.facing
    return {
      ok: block.name === a.item_name && orientationMatches,
      orientationMatches,
      message: 'Placement readback',
      block: actual
    }
  }
  throw new Error('No suitable support face')
}

async function handoff (bot, a) {
  const peer = builders.get(a.target_player_name)
  if (!peer || peer === bot || bot.entity.position.distanceTo(peer.entity.position) > 3) {
    throw new Error('Recipient must be another builder within three blocks')
  }
  const item = registry.itemsByName[a.item_name]
  if (!item || bot.inventory.count(item.id, null) < a.item_count) throw new Error('Insufficient stock')
  const before = peer.inventory.count(item.id, null)
  const range = bot.entity.position.distanceTo(peer.entity.position)
  await bot.lookAt(peer.entity.position.offset(0, range - 1.5, 0))
  await bot.toss(item.id, null, a.item_count)
  // The server applies a pickup delay to dropped stacks, even at the recipient's feet.
  for (let i = 0; i < 32; i++) {
    await bot.waitForTicks(2)
    if (peer.inventory.count(item.id, null) - before >= a.item_count) break
  }
  const gained = peer.inventory.count(item.id, null) - before
  const ok = gained >= a.item_count
  const result = { ok, message: 'Observed recipient inventory change', gained }
  if (!ok) {
    const drop = bot.nearestEntity(e => e.name === 'item' && e.getDroppedItem()?.type === item.id)
    if (drop && bot.entity.position.distanceTo(drop.position) <= 5) {
      result.nearbyDrop = coord(drop.position.floored())
    }
  }
  return result
}

async function chestAction (bot, a) {
  if (a.type === 'inspect_container' && a.item_name === 'inventory') {
    return { ok: true, items: itemCounts(bot.inventory.items()) }
  }
  const item = registry.itemsByName[a.item_name]
  if (!item && a.type !== 'inspect_container') throw new Error('Unknown item')
  const chests = bot.findBlocks({ matching: bot.registry.blocksByName.chest.id, maxDistance: 4, count: 12 })
  for (const p of chests) {
    if (a.position && !p.equals(new Vec3(...a.position))) continue
    const box = await bot.openContainer(bot.blockAt(p))
    try {
      if (a.type === 'inspect_container') {
        return { ok: true, items: itemCounts(box.containerItems()), chest: coord(p) }
      }
      if (a.type === 'withdraw') {
        const count = box.containerItems().filter(x => x.type === item.id).reduce((s, x) => s + x.count, 0)
        if (count < a.item_count) continue
        await box.withdraw(item.id, null, a.item_count)
      } else {
        await box.deposit(item.id, null, a.item_count)
      }
      return { ok: true, message: a.type, chest: coord(p) }
    } finally { box.close() }
  }
  throw new Error('No suitable chest within four blocks')
}

async function act (bot, a) {
  const pos = new Vec3(a.x, a.y, a.z)
  if (['place', 'break', 'use_item_on_block'].includes(a.type)) {
    if (pos.y < 103 || bot.entity.position.distanceTo(pos.offset(0.5, 0.5, 0.5)) > 4.5) {
      throw new Error('Outside reach or below platform')
    }
  }
  switch (a.type) {
    case 'observe': {
      const block = registry.blocksByName[a.item_name]
      const found = block ? bot.findBlocks({
        matching: block.id, maxDistance: a.radius || 16, count: a.item_num || 8
      }).map(coord) : []
      return { ok: true, message: 'Observed', found }
    }
    case 'idle': return { ok: true, message: 'Idle' }
    case 'talk': return { ok: true, message: 'Queued for the next round' }
    case 'wait':
      await sleep(a.seconds * 1000)
      return { ok: true, message: 'Waited. Check the next inbox.' }
    case 'submit': return { ok: true, message: 'Submitted' }
    case 'move': {
      if (pos.x < -76 || pos.x > 16 || pos.z < -32 || pos.z > 32 || pos.y < 103 || pos.y > 174) {
        throw new Error('Outside build site')
      }
      await bot.pathfinder.goto(new goals.GoalNear(pos.x, pos.y, pos.z, 3))
      return { ok: true, message: 'Navigation finished', position: coord(bot.entity.position.floored()) }
    }
    case 'place': return place(bot, a, pos)
    case 'break': {
      const block = bot.blockAt(pos)
      if (!block || !bot.canDigBlock(block) || air.has(block.name)) throw new Error('Cannot dig there')
      await bot.dig(block)
      return { ok: true, message: 'Dug block', block: record(bot.blockAt(pos)) }
    }
    case 'equip': {
      const item = bot.inventory.items().find(x => x.name === a.item_name)
      if (!item) throw new Error('Item missing from inventory')
      await bot.equip(item, a.slot)
      await bot.waitForTicks(2)
      const worn = bot.inventory.slots[bot.getEquipmentDestSlot(a.slot)]
      return { ok: worn?.name === a.item_name, equipped: worn?.name ?? null, slot: a.slot }
    }
    case 'use_item_on_block': {
      const block = bot.blockAt(pos)
      const item = bot.inventory.items().find(x => x.name === a.item_name)
      if (!block || air.has(block.name) || !item) throw new Error('A block and a held item are required')
      const above = pos.offset(0, 1, 0)
      const upper = bot.blockAt(above)
      if (!upper) throw new Error('Unloaded neighbor')
      const before = [block.stateId, upper.stateId]
      await bot.equip(item, 'hand')
      await bot.activateBlock(block)
      await bot.waitForTicks(4)
      if (bot.currentWindow) bot.closeWindow(bot.currentWindow)
      const now = [bot.blockAt(pos), bot.blockAt(above)]
      if (now.some(x => !x)) throw new Error('Use readback unavailable')
      return {
        ok: now.some((b, i) => b.stateId !== before[i]),
        message: 'Checked clicked block and block above', blocks: now.map(record)
      }
    }
    case 'withdraw':
    case 'inspect_container':
    case 'deposit': return chestAction(bot, a)
    case 'handoff': return handoff(bot, a)
    case 'craft': {
      const item = registry.itemsByName[a.item_name]
      if (!item) throw new Error('Unknown item')
      const table = bot.findBlock({ matching: registry.blocksByName.crafting_table.id, maxDistance: 4 })
      const recipe = bot.recipesFor(item.id, null, 1, table)[0]
      if (!recipe) throw new Error('No available recipe')
      await bot.craft(recipe, a.count, table)
      return { ok: true, message: 'Crafted' }
    }
    default: throw new Error('Unknown action')
  }
}

async function dispatch (req) {
  checked()
  switch (req.op) {
    case 'registry':
      return Object.fromEntries(registry.itemsArray.map(x => [x.name, x.stackSize]))
    case 'blocks': return registry.blocksArray.map(x => x.name)
    case 'connect':
      if (!Number.isInteger(req.port) || req.port < 1 || req.port > 65535) throw new Error('Bad port')
      observer = await join(req.port, 'build_judge')
      observer.on('blockUpdate', (_, block) => {
        if (block && block.position.y >= 103) changes.add(block.position.toString())
      })
      for (const name of req.team) builders.set(name, await join(req.port, name))
      return true
    case 'start': {
      for (const [i, bot] of [...builders.values()].entries()) {
        const selected = req.selected[i]
        if (!Number.isInteger(selected) || selected < 0 || selected > 8) throw new Error('Bad hotbar')
        if (bot.quickBarSlot !== selected) bot.setQuickBarSlot(selected)
      }
      await sleep(120)
      const slots = [...builders.values()].map(bot => ({
        selected: bot.quickBarSlot,
        slots: bot.inventory.slots.slice(9, 45).map(s => s ? [s.name, s.count] : null)
      }))
      const blocks = req.probes.map(p => {
        const b = observer.blockAt(new Vec3(...p), false)
        return b ? (air.has(b.name) ? 'air' : b.name) : null
      })
      const survival = [...builders.values()].every(bot => bot.game.gameMode === 'survival')
      return { slots, blocks, survival }
    }
    case 'clearChanges': changes.clear(); return true
    case 'changed': return changes.size
    case 'observe':
      return Object.fromEntries([...builders].map(([name, bot]) => [name, observe(bot)]))
    case 'local': {
      if (!Array.isArray(req.positions) || req.positions.length > 32) throw new Error('Bad local readback')
      const stamp = Date.now() / 1000
      return Object.fromEntries([...builders].map(([name, bot]) => {
        const blocks = req.positions.map(position => {
          if (!Array.isArray(position) || position.length !== 3 || !position.every(Number.isInteger)) {
            throw new Error('Invalid block position')
          }
          const at = new Vec3(...position)
          if (bot.entity.position.distanceTo(at) > 6) {
            return { position, loaded: false, reason: 'outside_local_radius_6' }
          }
          const block = bot.blockAt(at, false)
          if (!block) return { position, loaded: false }
          const props = block.getProperties()
          return { position, loaded: true, name: block.name, facing: props.facing ?? null, axis: props.axis ?? null }
        })
        return [name, { source: 'live_mineflayer.blockAt', observed_at: stamp, blocks }]
      }))
    }
    case 'act':
      try {
        const result = await act(builders.get(req.actor), req.action)
        checked()
        return result
      } catch (error) {
        checked()
        return { ok: false, message: String(error.message).split('\n')[0].slice(0, 240) }
      }
    case 'read': {
      // Never interpret an unloaded chunk as air. Project the actual world, including occluders.
      const [lo, hi] = req.bounds
      await sleep(150)
      const blocks = []
      for (let x = lo[0]; x <= hi[0]; x++) {
        for (let z = lo[2]; z <= hi[2]; z++) {
          for (let y = lo[1]; y <= hi[1]; y++) {
            const p = new Vec3(x, y, z)
            const block = observer.blockAt(p, false)
            if (!block) throw new Error('Unloaded checker chunk at ' + p)
            if (!air.has(block.name)) blocks.push(record(block))
          }
        }
      }
      return blocks
    }
    default: throw new Error('Unknown RPC')
  }
}

async function main () {
  for await (const line of readline.createInterface({ input: process.stdin })) {
    try {
      const result = await dispatch(JSON.parse(line))
      process.stdout.write(JSON.stringify({ result }) + '\n')
    } catch (error) {
      process.stdout.write(JSON.stringify({ error: String(error.message).slice(0, 300) }) + '\n')
    }
  }
  closing = true
  for (const bot of builders.values()) bot.quit()
  if (observer) observer.quit()
}
main().then(() => process.exit(0), () => process.exit(1))
