'use strict';
// Egress sink on a normal Docker bridge network. The isolated browser is on a
// different, internal network and must not be able to reach this container.
const http = require('node:http');
const dgram = require('node:dgram');

const udpPort = Number(process.env.UDP_PORT || 9998);
const httpPort = Number(process.env.HTTP_PORT || 8081);
const state = { udp: 0 };
const udp = dgram.createSocket('udp4');
udp.on('message', () => { state.udp += 1; });
udp.bind(udpPort, '0.0.0.0');
http.createServer((request, response) => {
  response.writeHead(200, { 'content-type': 'application/json' });
  response.end(JSON.stringify(state));
}).listen(httpPort, '0.0.0.0', () => console.log(JSON.stringify({ service: 'sink', udpPort, httpPort })));
